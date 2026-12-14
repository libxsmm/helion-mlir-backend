// Native call paths of compiled CPU entries (see native/__init__.py).
//
// EntryCall: the checks of CompiledEntry.call_in_place and the packed
// C-interface call, without Python objects per call.
// KernelRun: a compiled kernel's run(*args) for the argument metadata of the
// plan its first call recorded (driver._plan): checks the arguments,
// allocates the host code's fresh tensors, calls the entry.
// PreparedRun: a KernelRun with its other arguments bound
// (driver.prepared_call), and the size equalities its trace assumes checked.
//
// Runtime sizes: an entry argument's dim of size -1 has a symbol; a call binds
// each symbol to the size of the first argument that has it, and every other
// argument with that symbol must agree (driver._check_sizes). Such arguments
// are contiguous, or rows a fixed stride apart (a spec's row_stride: the
// entry's memref layout), and the descriptors get the call's sizes.
//
// A tensor of no elements is passed as a zeroed stand-in of its sizes, each
// at least 1 (as execution._packed_args does): the kernel accesses none of its
// elements, but a gather may read the first one in lanes its mask turns off.
//
// A check that fails makes the caller take the unchanged general path: these
// objects never raise for an argument they cannot take.

#include <cstring>
#include <Python.h>

#include <ATen/PythonTorchFunctionTLS.h>
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <c10/core/DispatchKeySet.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <c10/core/impl/TorchDispatchModeTLS.h>
#include <c10/util/SmallVector.h>
#include <torch/csrc/DynamicTypes.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/autograd/python_variable.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

using EntryFunc = void (*)(void**);
// Sizes and strides: several per argument and call, so kept in place.
using Ints = c10::SmallVector<int64_t, 6>;

// native.set_native_call(): off, every call takes the general path (checked
// per call: one load).
bool g_enabled = true;

// The dispatch keys of a plain dense CPU tensor (with or without autograd
// metadata, inference tensors included). Anything else -- conjugate or
// negative views, functionalization, functorch wrappers, Python (wrapper)
// subclasses, sparse, meta, other devices -- has more keys and is rejected.
const c10::DispatchKeySet kPlainCpu({
    c10::DispatchKey::CPU,
    c10::DispatchKey::AutogradCPU,
    c10::DispatchKey::ADInplaceOrView,
    c10::DispatchKey::AutocastCPU,
});

// set_fresh_allocator: fresh tensors of min_bytes or more come from
// allocator(sizes, dtype) when it returns a tensor; else from at::empty.
PyObject* g_fresh_allocator = nullptr;
size_t g_fresh_min_bytes = 0;

at::Tensor fresh_tensor(const Ints& sizes, c10::ScalarType dtype) {
  int64_t count = 1;
  for (int64_t size : sizes) count *= size;
  if (g_fresh_allocator && static_cast<size_t>(count) * c10::elementSize(dtype) >= g_fresh_min_bytes) {
    PyObject* shape = PyTuple_New(static_cast<Py_ssize_t>(sizes.size()));
    for (size_t i = 0; shape && i < sizes.size(); ++i)
      PyTuple_SET_ITEM(shape, static_cast<Py_ssize_t>(i), PyLong_FromLongLong(sizes[i]));
    PyObject* made = shape ? PyObject_CallFunctionObjArgs(
                                 g_fresh_allocator, shape,
                                 reinterpret_cast<PyObject*>(torch::getTHPDtype(dtype)), nullptr)
                           : nullptr;
    Py_XDECREF(shape);
    if (!made) PyErr_Clear();
    if (made && THPVariable_Check(made)) {
      at::Tensor tensor = THPVariable_Unpack(made);
      Py_DECREF(made);
      return tensor;
    }
    Py_XDECREF(made);
  }
  return at::empty(sizes, at::TensorOptions().dtype(dtype).device(at::kCPU));
}

Ints contiguous_strides(const Ints& sizes) {
  Ints strides(sizes.size());
  int64_t step = 1;
  for (size_t i = sizes.size(); i-- > 0;) {
    strides[i] = step;
    step *= sizes[i] > 1 ? sizes[i] : 1;
  }
  return strides;
}

int64_t numel(const Ints& sizes) {
  int64_t n = 1;
  for (auto s : sizes) n *= s;
  return n;
}

bool read_ints(PyObject* seq, Ints& out) {
  PyObject* fast = PySequence_Fast(seq, "expected a sequence of ints");
  if (!fast) return false;
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
  out.resize(n);
  for (Py_ssize_t i = 0; i < n; ++i) {
    out[i] = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(fast, i));
    if (out[i] == -1 && PyErr_Occurred()) {
      Py_DECREF(fast);
      return false;
    }
  }
  Py_DECREF(fast);
  return true;
}

bool read_dtype(PyObject* obj, at::ScalarType& out) {
  if (!THPDtype_Check(obj)) {
    PyErr_SetString(PyExc_TypeError, "expected a torch.dtype");
    return false;
  }
  out = reinterpret_cast<THPDtype*>(obj)->scalar_type;
  return true;
}

// A plain tensor of exactly these dtype, sizes and strides, its data aligned;
// its data pointer in ``ptr``, 0 for a tensor of no elements (call_entry passes
// a stand-in). A size of -1 in ``sizes`` takes any size; the tensor must then
// be contiguous, or with ``strides`` of one entry hold its rows that far apart
// (-1: any distance that keeps them apart), each row contiguous, and
// ``actual``, if given, gets its sizes.
// A tensor whose metadata cannot be read (a c10 error) does not match.
bool tensor_matches(const at::Tensor& t, at::ScalarType dtype, const Ints& sizes,
                    const Ints& strides, int64_t alignment, int64_t& ptr,
                    Ints* actual = nullptr) {
  try {
    if (!t.defined() || (t.key_set() | kPlainCpu) != kPlainCpu ||
        t.layout() != at::kStrided || !t.has_storage() || t.scalar_type() != dtype)
      return false;
    const auto* impl = t.unsafeGetTensorImpl();
    if (impl->has_symbolic_sizes_strides()) return false;
    const auto t_sizes = impl->sizes();
    const auto t_strides = impl->strides();
    if (t_sizes.size() != sizes.size()) return false;
    // A size-1 dim's stride addresses nothing (torch's contiguity ignores it
    // too, e.g. ``x.transpose(1, 2)`` of a ``[b, n, 1]`` tensor).
    if (std::find(sizes.begin(), sizes.end(), -1) != sizes.end()) {
      Ints own(t_sizes.begin(), t_sizes.end());
      for (size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i] == -1 ? own[i] < 0 : own[i] != sizes[i]) return false;
      Ints contiguous = contiguous_strides(own);
      if (strides.size() == 1 && sizes.size() > 1) {
        // Rows that far apart, or for -1 any distance that keeps them apart.
        if (strides[0] == -1 && own[0] > 1 && t_strides[0] < numel(own) / own[0]) return false;
        contiguous[0] = strides[0] == -1 ? t_strides[0] : strides[0];
      }
      for (size_t i = 0; i < sizes.size(); ++i)
        if (t_strides[i] != contiguous[i] && own[i] != 1) return false;
      if (actual) *actual = std::move(own);
    } else {
      for (size_t i = 0; i < sizes.size(); ++i)
        if (t_sizes[i] != sizes[i] || (t_strides[i] != strides[i] && sizes[i] != 1))
          return false;
      if (actual) *actual = sizes;
    }
    if (t.is_neg() || t.is_conj()) return false;
    if (impl->numel() == 0) {
      ptr = 0;
      return true;
    }
    ptr = reinterpret_cast<int64_t>(t.data_ptr());
    return ptr != 0 && (alignment <= 1 || ptr % alignment == 0);
  } catch (const c10::Error&) {
    return false;
  }
}

bool initialized(const void* field, const char* type) {
  if (field) return true;
  PyErr_Format(PyExc_RuntimeError, "%s was not initialized", type);
  return false;
}

// --------------------------------------------------------------------------
// EntryCall

struct ArgSpec {
  at::ScalarType dtype;
  Ints sizes, strides;  // sizes: -1 at a runtime dim (strides then per call)
  Ints syms;            // per dim: its symbol, -1 for a static size
  int64_t nbytes;       // static specs only
  int64_t row_stride;   // dim 0's stride (rows apart): fixed, -1 the call's; 0: contiguous
  bool inout;
  bool dynamic;
  bool scalar;          // an int64 runtime scalar: the value of syms[0]
};

struct EntryCall {
  PyObject_HEAD
  EntryFunc func;
  int64_t alignment;
  std::vector<ArgSpec>* specs;
  Ints* words;                 // descriptor template: sizes and strides set
  std::vector<size_t>* slots;  // start of each descriptor in words
  int nsyms;                   // symbols of runtime sizes; 0: a static entry
  at::Tensor* stand_in;        // zeroed bytes for tensors of no elements, grown
};

// The sizes of entry argument ``spec`` for the bound symbol values.
Ints spec_sizes(const ArgSpec& spec, const Ints& symvals) {
  if (spec.scalar) return Ints{symvals[spec.syms[0]]};
  Ints sizes(spec.sizes);
  for (size_t d = 0; d < sizes.size(); ++d)
    if (spec.syms[d] >= 0) sizes[d] = symvals[spec.syms[d]];
  return sizes;
}

// The strides entry argument ``spec`` takes for ``sizes``: contiguous, or
// rows its row stride apart (``row``, the call's, for a row stride of -1).
Ints spec_strides(const ArgSpec& spec, const Ints& sizes, int64_t row = 0) {
  Ints strides = contiguous_strides(sizes);
  if (spec.row_stride && !strides.empty())
    strides[0] = spec.row_stride > 0 ? spec.row_stride : row ? row : strides[0];
  return strides;
}

// The bytes from the first to past the last element of entry argument
// ``spec`` of ``sizes`` (0 without elements).
int64_t spec_span(const ArgSpec& spec, const Ints& sizes, int64_t row = 0) {
  if (numel(sizes) == 0) return 0;
  const Ints strides = spec_strides(spec, sizes, row);
  int64_t last = 0;
  for (size_t d = 0; d < sizes.size(); ++d) last += (sizes[d] - 1) * strides[d];
  return static_cast<int64_t>(c10::elementSize(spec.dtype)) * (last + 1);
}

// Binds symbol ``sym`` to ``value`` or checks it against its binding.
bool bind_symbol(Ints& symvals, int64_t sym, int64_t value) {
  if (value < 0) return false;
  if (symvals[sym] < 0) symvals[sym] = value;
  return symvals[sym] == value;
}

PyTypeObject EntryCallType = {PyVarObject_HEAD_INIT(nullptr, 0)};

// Checks the pointers for aliasing (no inout overlaps another argument),
// fills the descriptors and calls the entry without the GIL. ``sizes``: each
// argument's sizes in this call (an entry with runtime sizes), else nullptr;
// ``rows``: each argument's row stride in this call (for a spec's -1).
bool call_entry(EntryCall* self, const Ints& pointers,
                const std::vector<Ints>* sizes = nullptr, const Ints* rows = nullptr) {
  const auto& specs = *self->specs;
  const size_t n = specs.size();
  Ints words(*self->words);
  const size_t descriptors = words.size() - 2 * n;
  const auto base = reinterpret_cast<int64_t>(words.data());
  if (!sizes) {
    // A static entry: no runtime sizes or scalars (the path as it was
    // before runtime sizes, no per-call allocation but the words).
    for (size_t i = 0; i < n; ++i) {
      if (!specs[i].inout) continue;
      const int64_t start = pointers[i], end = start + specs[i].nbytes;
      for (size_t j = 0; j < n; ++j)
        if (j != i && pointers[j] < end && start < pointers[j] + specs[j].nbytes)
          return false;
    }
    for (size_t i = 0; i < n; ++i) {
      const size_t slot = (*self->slots)[i];
      words[slot] = words[slot + 1] = pointers[i];
      words[descriptors + i] = base + 8 * static_cast<int64_t>(slot);
      words[descriptors + n + i] = base + 8 * static_cast<int64_t>(descriptors + i);
    }
  } else {
    Ints nbytes(n);
    for (size_t i = 0; i < n; ++i)
      nbytes[i] = specs[i].scalar ? 0 : spec_span(specs[i], (*sizes)[i], rows ? (*rows)[i] : 0);
    for (size_t i = 0; i < n; ++i) {
      if (!specs[i].inout || specs[i].scalar) continue;
      const int64_t start = pointers[i], end = start + nbytes[i];
      for (size_t j = 0; j < n; ++j)
        if (j != i && !specs[j].scalar && pointers[j] < end && start < pointers[j] + nbytes[j])
          return false;
    }
    for (size_t i = 0; i < n; ++i) {
      const size_t slot = (*self->slots)[i];
      if (specs[i].scalar) {
        // The packed argument points at the value (its descriptor's first word).
        words[slot] = (*sizes)[i][0];
        words[descriptors + i] = 0;
        words[descriptors + n + i] = base + 8 * static_cast<int64_t>(slot);
        continue;
      }
      words[slot] = words[slot + 1] = pointers[i];
      if (specs[i].dynamic) {
        const Ints& own = (*sizes)[i];
        const Ints strides = spec_strides(specs[i], own, rows ? (*rows)[i] : 0);
        const size_t rank = own.size();
        for (size_t d = 0; d < rank; ++d) {
          words[slot + 3 + d] = own[d];
          words[slot + 3 + rank + d] = strides[d];
        }
      }
      words[descriptors + i] = base + 8 * static_cast<int64_t>(slot);
      words[descriptors + n + i] = base + 8 * static_cast<int64_t>(descriptors + i);
    }
  }
  // Tensors of no elements (pointer 0): one stand-in, as large as the largest
  // of them with each size at least 1, zeroed; held here for the call.
  int64_t stand_in_bytes = 0;
  for (size_t i = 0; i < n; ++i) {
    if (specs[i].scalar || pointers[i] != 0) continue;
    int64_t bytes = static_cast<int64_t>(c10::elementSize(specs[i].dtype));
    for (int64_t size : sizes ? (*sizes)[i] : specs[i].sizes) bytes *= std::max<int64_t>(size, 1);
    stand_in_bytes = std::max(stand_in_bytes, bytes);
  }
  at::Tensor stand_in;
  if (stand_in_bytes) {
    if (!self->stand_in->defined() || self->stand_in->numel() < stand_in_bytes)
      *self->stand_in =
          at::zeros({stand_in_bytes}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    stand_in = *self->stand_in;
    const auto data = reinterpret_cast<int64_t>(stand_in.data_ptr());
    for (size_t i = 0; i < n; ++i) {
      if (specs[i].scalar || pointers[i] != 0) continue;
      const size_t slot = (*self->slots)[i];
      words[slot] = words[slot + 1] = data;
    }
  }
  void** packed = reinterpret_cast<void**>(words.data() + descriptors + n);
  EntryFunc func = self->func;
  Py_BEGIN_ALLOW_THREADS
  func(packed);
  Py_END_ALLOW_THREADS
  return true;
}

// EntryCall(address, [(sizes, dtype, inout), ...], alignment[, symbols]):
// symbols, per argument, per dim the symbol of a runtime size (-1 in sizes)
// or -1 (static), the symbols numbered from 0.
int EntryCall_init(EntryCall* self, PyObject* args, PyObject*) {
  unsigned long long address;
  PyObject* spec_list;
  long long alignment;
  PyObject* sym_list = nullptr;
  if (!PyArg_ParseTuple(args, "KOL|O", &address, &spec_list, &alignment, &sym_list))
    return -1;
  if (self->specs) {
    PyErr_SetString(PyExc_RuntimeError, "EntryCall is already initialized");
    return -1;
  }
  if (!address) {
    PyErr_SetString(PyExc_ValueError, "EntryCall: address 0");
    return -1;
  }
  std::vector<ArgSpec> specs;
  Ints words;
  std::vector<size_t> slots;
  PyObject* fast = PySequence_Fast(spec_list, "specs must be a sequence");
  if (!fast) return -1;
  PyObject* fast_syms =
      sym_list && sym_list != Py_None ? PySequence_Fast(sym_list, "symbols") : nullptr;
  if (sym_list && sym_list != Py_None && !fast_syms) {
    Py_DECREF(fast);
    return -1;
  }
  int nsyms = 0;
  for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(fast); ++i) {
    PyObject *sizes, *dtype;
    int inout;
    long long row_stride = 0;
    ArgSpec spec;
    bool ok = PyArg_ParseTuple(PySequence_Fast_GET_ITEM(fast, i), "OOp|L", &sizes, &dtype,
                               &inout, &row_stride) &&
        read_ints(sizes, spec.sizes) && read_dtype(dtype, spec.dtype);
    if (ok && fast_syms) {
      ok = i < PySequence_Fast_GET_SIZE(fast_syms) &&
          read_ints(PySequence_Fast_GET_ITEM(fast_syms, i), spec.syms);
    } else if (ok) {
      spec.syms.assign(spec.sizes.size(), -1);
    }
    spec.dynamic = false;
    // An int64 runtime scalar: sizes () and one symbol, its value.
    spec.scalar = ok && spec.sizes.empty() && spec.syms.size() == 1 && spec.syms[0] >= 0 &&
        spec.dtype == at::kLong && !inout;
    if (spec.scalar) {
      nsyms = std::max(nsyms, static_cast<int>(spec.syms[0]) + 1);
      spec.dynamic = true;
    }
    for (size_t d = 0; ok && !spec.scalar && d < spec.sizes.size(); ++d) {
      // A runtime size has a symbol; a static one has none.
      ok = spec.syms.size() == spec.sizes.size() &&
          (spec.sizes[d] == -1) == (spec.syms[d] >= 0) && spec.sizes[d] >= -1;
      if (ok && spec.syms[d] >= 0) {
        spec.dynamic = true;
        nsyms = std::max(nsyms, static_cast<int>(spec.syms[d]) + 1);
      }
    }
    if (ok && !spec.scalar && spec.syms.size() != spec.sizes.size()) ok = false;
    if (!ok) {
      if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "EntryCall: bad sizes or symbols");
      Py_DECREF(fast);
      Py_XDECREF(fast_syms);
      return -1;
    }
    // Rows apart: a runtime row count (dim 0), rows of static sizes.
    if (ok && row_stride &&
        (row_stride < -1 || spec.scalar || spec.sizes.size() < 2 || spec.sizes[0] != -1 ||
         std::count(spec.sizes.begin() + 1, spec.sizes.end(), -1))) {
      PyErr_SetString(PyExc_ValueError, "EntryCall: a row stride needs runtime rows of static sizes");
      Py_DECREF(fast);
      Py_XDECREF(fast_syms);
      return -1;
    }
    spec.row_stride = row_stride;
    spec.strides = spec_strides(spec, spec.sizes);
    spec.nbytes = spec.dynamic
        ? -1
        : static_cast<int64_t>(c10::elementSize(spec.dtype)) * numel(spec.sizes);
    spec.inout = inout;
    slots.push_back(words.size());
    words.insert(words.end(), {0, 0, 0});
    words.insert(words.end(), spec.sizes.begin(), spec.sizes.end());
    words.insert(words.end(), spec.strides.begin(), spec.strides.end());
    specs.push_back(std::move(spec));
  }
  Py_DECREF(fast);
  Py_XDECREF(fast_syms);
  words.resize(words.size() + 2 * specs.size(), 0);
  self->func = reinterpret_cast<EntryFunc>(address);
  self->alignment = alignment;
  self->nsyms = nsyms;
  self->specs = new std::vector<ArgSpec>(std::move(specs));
  self->words = new Ints(std::move(words));
  self->slots = new std::vector<size_t>(std::move(slots));
  self->stand_in = new at::Tensor();
  return 0;
}

void EntryCall_dealloc(EntryCall* self) {
  delete self->specs;
  delete self->words;
  delete self->slots;
  delete self->stand_in;
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

// call(values) -> bool: True if the entry ran with ``values`` as they are.
PyObject* EntryCall_call(EntryCall* self, PyObject* values) {
  HANDLE_TH_ERRORS
  if (!initialized(self->specs, "EntryCall")) return nullptr;
  if (!g_enabled || self->nsyms) Py_RETURN_FALSE;
  PyObject* fast = PySequence_Fast(values, "values must be a sequence");
  if (!fast) return nullptr;
  const auto& specs = *self->specs;
  const size_t n = specs.size();
  bool ok = static_cast<size_t>(PySequence_Fast_GET_SIZE(fast)) == n;
  Ints pointers(n);
  for (size_t i = 0; ok && i < n; ++i) {
    PyObject* value = PySequence_Fast_GET_ITEM(fast, i);
    ok = THPVariable_CheckExact(value) &&
        tensor_matches(THPVariable_Unpack(value), specs[i].dtype, specs[i].sizes,
                       specs[i].strides, self->alignment, pointers[i]);
  }
  // ``fast`` (the list or a new reference to it) keeps the tensors alive.
  ok = ok && call_entry(self, pointers);
  Py_DECREF(fast);
  return PyBool_FromLong(ok);
  END_HANDLE_TH_ERRORS
}

PyObject* EntryCall_dynamic_sizes(EntryCall* self, void*) {
  if (!initialized(self->specs, "EntryCall")) return nullptr;
  return PyBool_FromLong(self->nsyms > 0);
}

// symbols -> per argument, per dim: the symbol of a runtime size, else -1.
PyObject* EntryCall_symbols(EntryCall* self, void*) {
  if (!initialized(self->specs, "EntryCall")) return nullptr;
  const auto& specs = *self->specs;
  PyObject* out = PyList_New(static_cast<Py_ssize_t>(specs.size()));
  for (size_t i = 0; out && i < specs.size(); ++i) {
    PyObject* row = PyTuple_New(static_cast<Py_ssize_t>(specs[i].syms.size()));
    for (size_t d = 0; row && d < specs[i].syms.size(); ++d)
      PyTuple_SET_ITEM(row, static_cast<Py_ssize_t>(d), PyLong_FromLongLong(specs[i].syms[d]));
    if (!row) {
      Py_DECREF(out);
      return nullptr;
    }
    PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i), row);
  }
  return out;
}

PyGetSetDef EntryCall_getset[] = {
    {"dynamic_sizes", reinterpret_cast<getter>(EntryCall_dynamic_sizes), nullptr,
     "the entry has runtime sizes", nullptr},
    {"symbols", reinterpret_cast<getter>(EntryCall_symbols), nullptr,
     "per argument, per dim the symbol of a runtime size or -1", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr}};

PyMethodDef EntryCall_methods[] = {
    {"call", reinterpret_cast<PyCFunction>(EntryCall_call), METH_O,
     "call(values) -> bool: run the entry if every value is a tensor it takes as is"},
    {nullptr, nullptr, 0, nullptr}};

// --------------------------------------------------------------------------
// KernelRun

// Parameters: a tensor, an object compared by identity, a scalar compared by
// type and == (floats by their bits: 0.0 == -0.0), an hl.constexpr compared by
// type and its value's type and likewise,
// a function compared by its code (==) and its closure cells' contents (each by
// identity, or as kEqual / kConstExpr), as Helion keys it.
enum Kind { kTensor = 0, kIdentity = 1, kEqual = 2, kConstExpr = 3, kFunction = 4 };
// kSymbol: an entry's runtime scalar that is a runtime size (index -1).
enum Source { kParam = 0, kFresh = 1, kSymbol = 2 };  // entry arguments, result

struct Param {
  int kind;
  PyObject* value;  // other kinds: the recorded object (owned)
  at::ScalarType dtype;
  Ints sizes, strides;  // kFunction: sizes holds the cells' kinds
  PyObject* cells;      // kFunction: the cells' contents when planned (owned)
};

// 1 if ``a`` matches the recorded ``b`` of ``kind`` (kIdentity, kEqual or
// kConstExpr), 0 if not, -1 on a Python error.
int same_value(int kind, PyObject* a, PyObject* b) {
  if (kind == kIdentity) return a == b;
  if (Py_TYPE(a) != Py_TYPE(b)) return 0;
  if (kind == kConstExpr) {  // a NamedTuple (value,)
    if (!PyTuple_Check(a) || PyTuple_GET_SIZE(a) != 1) return 0;
    a = PyTuple_GET_ITEM(a, 0);
    b = PyTuple_GET_ITEM(b, 0);
    if (Py_TYPE(a) != Py_TYPE(b)) return 0;
  }
  if (PyFloat_CheckExact(a)) {
    const double x = PyFloat_AS_DOUBLE(a), y = PyFloat_AS_DOUBLE(b);
    return std::memcmp(&x, &y, sizeof x) == 0;
  }
  return PyObject_RichCompareBool(a, b, Py_EQ);
}

int same_function(const Param& p, PyObject* fn) {
  if (fn == p.value) return 1;
  if (!PyFunction_Check(fn)) return 0;
  // Equal code and closure cells, e.g. a new closure per call. The kernel's
  // function key already told apart functions of other globals or defaults
  // (inject.py) and led here only if they matched; a bound kernel called
  // directly with another function is not checked for them, on any path.
  const int same_code =
      PyObject_RichCompareBool(PyFunction_GET_CODE(fn), PyFunction_GET_CODE(p.value), Py_EQ);
  if (same_code <= 0) return same_code;
  PyObject* closure = PyFunction_GET_CLOSURE(fn);
  const Py_ssize_t n = closure ? PyTuple_GET_SIZE(closure) : 0;
  if (n != PyTuple_GET_SIZE(p.cells)) return 0;
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* content = PyCell_GET(PyTuple_GET_ITEM(closure, i));
    if (!content) return 0;
    const int same = same_value(static_cast<int>(p.sizes[i]), content,
                                PyTuple_GET_ITEM(p.cells, i));
    if (same <= 0) return same;
  }
  return 1;
}

struct Fresh {
  at::ScalarType dtype;
  Ints sizes;  // -1 at a runtime size: the value of its symbol
  Ints syms;   // per dim: that symbol, else -1
};

struct Plan {
  std::vector<Param> params;
  std::vector<std::pair<int, int>> sources;  // (Source, index) per entry argument
  std::vector<Fresh> fresh;
  std::pair<int, int> result;  // index -1: None
};

enum State { kUnplanned = 0, kPlanning = 1, kPlanned = 2, kNoPlan = 3 };

// Which check sent a planned call to the general path (call_trace.py names them).
// Written on that path only: a native call pays nothing for them.
enum Refusal {
  kRefusedArgCount = 0,
  kRefusedDispatch = 1,
  kRefusedHooks = 2,
  kRefusedArgument = 3,  // index: the argument
  kRefusedEntryArg = 4,  // index: the entry argument (alignment, or its own metadata)
  kRefusedAliasing = 5,
  kRefusalKinds = 6,
};

struct KernelRun {
  PyObject_HEAD
  PyObject* general;  // the Python run(*args)
  PyObject* planner;  // planner(kernel_run, *args): the first call
  PyObject* entry;    // EntryCall
  PyObject* hooks;    // (target type, base prepare_call, base finish_call)
  Plan* plan;
  int state;
  bool retry;  // set by the planner (retry()): no plan now, plan on a later call
  unsigned long long native_calls;  // calls that ran natively (tests, profiling)
  unsigned long long refusals[kRefusalKinds];  // refused calls, per check
  int last_refusal, last_refusal_index;        // the latest; kind -1: none yet
};

PyTypeObject KernelRunType = {PyVarObject_HEAD_INIT(nullptr, 0)};

void free_plan(Plan* plan) {
  if (!plan) return;
  for (auto& p : plan->params) {
    Py_XDECREF(p.value);
    Py_XDECREF(p.cells);
  }
  delete plan;
}

int KernelRun_init(KernelRun* self, PyObject* args, PyObject*) {
  PyObject *general, *planner;
  if (!PyArg_ParseTuple(args, "OO", &general, &planner)) return -1;
  if (self->general) {
    PyErr_SetString(PyExc_RuntimeError, "KernelRun is already initialized");
    return -1;
  }
  Py_INCREF(general);
  Py_INCREF(planner);
  self->general = general;
  self->planner = planner;
  self->last_refusal = -1;
  return 0;
}

int KernelRun_traverse(KernelRun* self, visitproc visit, void* arg) {
  Py_VISIT(self->general);
  Py_VISIT(self->planner);
  Py_VISIT(self->entry);
  Py_VISIT(self->hooks);
  if (self->plan)
    for (auto& p : self->plan->params) {
      Py_VISIT(p.value);
      Py_VISIT(p.cells);
    }
  return 0;
}

// Afterwards a call raises (general is null) and no prepared call runs the plan.
int KernelRun_clear(KernelRun* self) {
  Plan* plan = self->plan;
  self->plan = nullptr;
  self->state = kNoPlan;
  Py_CLEAR(self->general);
  Py_CLEAR(self->planner);
  Py_CLEAR(self->entry);
  Py_CLEAR(self->hooks);
  free_plan(plan);
  return 0;
}

void KernelRun_dealloc(KernelRun* self) {
  PyObject_GC_UnTrack(self);
  KernelRun_clear(self);
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

// The target's call hooks are still the defaults (they may be replaced after
// the plan was built; CompiledEntry.call_in_place checks the same).
// Attribute names looked up per call, interned once (module init).
PyObject* g_prepare_call = nullptr;
PyObject* g_finish_call = nullptr;
PyObject* g_run = nullptr;

bool default_hooks(KernelRun* self) {
  PyObject* type = PyTuple_GET_ITEM(self->hooks, 0);
  PyObject* names[2] = {g_prepare_call, g_finish_call};
  for (int i = 0; i < 2; ++i) {
    PyObject* hook = PyObject_GetAttr(type, names[i]);
    if (!hook) {
      PyErr_Clear();
      return false;
    }
    const bool same = hook == PyTuple_GET_ITEM(self->hooks, 1 + i);
    Py_DECREF(hook);
    if (!same) return false;
  }
  return true;
}

// No Python torch-function or dispatch mode and no thread-local dispatch keys
// included beyond the defaults (e.g. functorch's transforms): torch.empty
// could then dispatch differently from at::empty.
bool plain_dispatch() {
  if (at::impl::torch_function_mode_enabled() ||
      c10::impl::TorchDispatchModeTLS::stack_len() > 0)
    return false;
  const auto included = c10::impl::tls_local_dispatch_key_set().included_;
  return (included | c10::default_included_set) == c10::default_included_set;
}

// A prepared call's argument views: the caller passes a contiguous tensor of
// ``sizes`` for a tensor parameter whose plan is contiguous with the same
// number of elements; it stands for its view of the plan's sizes (same data).
struct View {
  bool set = false;
  Ints sizes, strides;
};

// Why ``args`` can't run the plan, as far as is known before allocating: the
// checks of run_plan, without running anything or changing the plan's records.
// Returns the Refusal with ``index`` set, -1 if the checks pass, -2 on a Python
// error.
int check_arguments(KernelRun* self, PyObject* const* args, Py_ssize_t nargs,
                    const std::vector<View>* views, int& index) {
  const Plan* plan = self->plan;
  index = -1;
  if (nargs != static_cast<Py_ssize_t>(plan->params.size())) return kRefusedArgCount;
  if (!plain_dispatch()) return kRefusedDispatch;
  if (!default_hooks(self)) return kRefusedHooks;
  for (Py_ssize_t i = 0; i < nargs; ++i) {
    PyObject* arg = args[i];
    const Param& p = plan->params[i];
    if (p.kind == kTensor) {
      const bool viewed = views && (*views)[i].set;
      int64_t ptr;
      if (!THPVariable_CheckExact(arg) ||
          !tensor_matches(THPVariable_Unpack(arg), p.dtype,
                          viewed ? (*views)[i].sizes : p.sizes,
                          viewed ? (*views)[i].strides : p.strides, 1, ptr)) {
        index = static_cast<int>(i);
        return kRefusedArgument;
      }
    } else {
      const int same =
          p.kind == kFunction ? same_function(p, arg) : same_value(p.kind, arg, p.value);
      if (same < 0) return -2;
      if (same == 0) {
        index = static_cast<int>(i);
        return kRefusedArgument;
      }
    }
  }
  return -1;
}

void note_refusal(KernelRun* self, int refusal, int index) {
  ++self->refusals[refusal];
  self->last_refusal = refusal;
  self->last_refusal_index = index;
}

// The sizes ``pattern`` (-1: any) with its -1 set from ``count`` elements;
// false if it has more than one -1 or ``count`` doesn't fit.
bool infer_size(Ints& pattern, int64_t count) {
  int64_t known = 1;
  int open = -1;
  for (size_t d = 0; d < pattern.size(); ++d) {
    if (pattern[d] != -1) {
      known *= pattern[d];
    } else if (open >= 0) {
      return false;
    } else {
      open = static_cast<int>(d);
    }
  }
  if (open < 0) return known == count;
  if (known <= 0 || count % known) return false;
  pattern[open] = count / known;
  return true;
}

// run_plan for an entry with runtime sizes, after check_arguments: binds the
// symbols from the arguments, allocates the fresh tensors of the call's sizes
// and calls the entry with them (see call_entry).
PyObject* run_dynamic_plan(KernelRun* self, PyObject* const* args,
                           const std::vector<View>* views, const Ints* result_sizes,
                           bool& fallback) {
  const Plan* plan = self->plan;
  EntryCall* entry = reinterpret_cast<EntryCall*>(self->entry);
  const auto& specs = *entry->specs;
  const auto& r = plan->result;
  const bool reshaped = result_sizes && r.first == kFresh;
  const size_t n = specs.size();
  auto refuse = [&](int refusal, size_t i) -> PyObject* {
    note_refusal(self, refusal, static_cast<int>(i));
    return nullptr;
  };
  Ints symvals(entry->nsyms, -1);
  for (size_t i = 0; i < n; ++i) {
    const auto& s = plan->sources[i];
    const auto& spec = specs[i];
    if (s.first != kParam || !spec.dynamic || spec.scalar) continue;
    const at::Tensor& t = THPVariable_Unpack(args[s.second]);
    if (views && (*views)[s.second].set) {
      // The caller's contiguous tensor stands for the entry's sizes (one of
      // them a runtime size, validate checked): that size from its count.
      Ints own(spec.sizes);
      if (!infer_size(own, t.numel())) return refuse(kRefusedEntryArg, i);
      for (size_t d = 0; d < own.size(); ++d)
        if (spec.syms[d] >= 0 && !bind_symbol(symvals, spec.syms[d], own[d]))
          return refuse(kRefusedEntryArg, i);
      continue;
    }
    if (t.dim() != static_cast<int64_t>(spec.sizes.size())) return refuse(kRefusedEntryArg, i);
    for (size_t d = 0; d < spec.sizes.size(); ++d)
      if (spec.syms[d] >= 0 && !bind_symbol(symvals, spec.syms[d], t.size(d)))
        return refuse(kRefusedEntryArg, i);
  }
  std::vector<Ints> sizes(n);
  for (size_t i = 0; i < n; ++i) {
    for (int64_t sym : specs[i].syms)
      if (sym >= 0 && symvals[sym] < 0) return refuse(kRefusedEntryArg, i);
    sizes[i] = spec_sizes(specs[i], symvals);
  }
  std::vector<at::Tensor> fresh;
  fresh.reserve(plan->fresh.size());
  for (size_t k = 0; k < plan->fresh.size(); ++k) {
    const auto& f = plan->fresh[k];
    Ints own(f.sizes);
    for (size_t d = 0; d < own.size(); ++d) {
      if (f.syms[d] < 0) continue;
      if (symvals[f.syms[d]] < 0) return refuse(kRefusedEntryArg, n);
      own[d] = symvals[f.syms[d]];
    }
    if (reshaped && r.second == static_cast<int>(k)) {
      Ints shape(*result_sizes);
      if (!infer_size(shape, numel(own))) return refuse(kRefusedEntryArg, n);
      own = std::move(shape);
    }
    fresh.push_back(fresh_tensor(own, f.dtype));
  }
  Ints pointers(n), rows(n, 0);
  for (size_t i = 0; i < n; ++i) {
    const auto& s = plan->sources[i];
    if (specs[i].scalar) continue;  // its value: the symbol's (call_entry)
    const bool viewed = s.first == kParam ? views && (*views)[s.second].set
                                          : reshaped && r.second == s.second;
    const at::Tensor& t =
        s.first == kParam ? THPVariable_Unpack(args[s.second]) : fresh[s.second];
    // A viewed tensor: contiguous, of the entry's number of elements.
    Ints own = viewed ? Ints(t.sizes().begin(), t.sizes().end()) : sizes[i];
    // A row stride of the call's (checked against the plan's when planned).
    if (specs[i].row_stride == -1 && !viewed && t.dim() > 0) {
      rows[i] = t.stride(0);
      if (own[0] > 1 && rows[i] < numel(own) / own[0]) return refuse(kRefusedEntryArg, i);
    }
    if ((viewed && numel(own) != numel(sizes[i])) ||
        !tensor_matches(t, specs[i].dtype, own, spec_strides(specs[i], own, rows[i]),
                        entry->alignment, pointers[i]))
      return refuse(kRefusedEntryArg, i);
  }
  // ``args`` (owned by our caller) and ``fresh`` keep the tensors alive.
  if (!call_entry(entry, pointers, &sizes, &rows)) return refuse(kRefusedAliasing, -1);
  fallback = false;
  ++self->native_calls;
  if (r.second < 0) Py_RETURN_NONE;
  if (r.first == kParam) {
    Py_INCREF(args[r.second]);
    return args[r.second];
  }
  return THPVariable_Wrap(std::move(fresh[r.second]));
}

// A prepared call's tie: parameter ``a``'s size in dim ``da`` equals parameter
// ``b``'s in ``db`` (sizes its kernel's trace assumed equal).
struct Tie {
  int a, da, b, db;
};

// The size of parameter ``i`` in ``dim`` for a call of ``args`` that passed
// check_arguments (so a plain tensor parameter): the kernel's view of a viewed
// one, as run_dynamic_plan finds it; -1 if there is none.
int64_t param_size(const Plan* plan, PyObject* const* args, const std::vector<View>* views,
                   int i, int dim) {
  if (plan->params[i].kind != kTensor || !THPVariable_CheckExact(args[i])) return -1;
  const at::Tensor& t = THPVariable_Unpack(args[i]);
  try {
    const auto* impl = t.unsafeGetTensorImpl();
    if ((t.key_set() | kPlainCpu) != kPlainCpu || t.layout() != at::kStrided ||
        impl->has_symbolic_sizes_strides())
      return -1;
    if (!(views && (*views)[i].set))
      return dim < static_cast<int>(impl->sizes().size()) ? impl->sizes()[dim] : -1;
    Ints sizes(plan->params[i].sizes);
    if (dim >= static_cast<int>(sizes.size()) || !infer_size(sizes, impl->numel())) return -1;
    return sizes[dim];
  } catch (const c10::Error&) {
    return -1;
  }
}

// The first tie that ``args`` break, -1 if none.
int broken_tie(const Plan* plan, PyObject* const* args, const std::vector<View>* views,
               const std::vector<Tie>& ties) {
  for (size_t k = 0; k < ties.size(); ++k) {
    const Tie& tie = ties[k];
    const int64_t size = param_size(plan, args, views, tie.a, tie.da);
    if (size < 0 || size != param_size(plan, args, views, tie.b, tie.db))
      return static_cast<int>(k);
  }
  return -1;
}

// Runs the plan natively for ``args``. Returns a new reference, or nullptr
// with ``fallback`` set if the call must take the general path (nullptr
// without it: a Python error).
PyObject* run_plan(KernelRun* self, PyObject* const* args, Py_ssize_t nargs,
                   const std::vector<View>* views, const Ints* result_sizes,
                   bool& fallback, const std::vector<Tie>* ties = nullptr) {
  fallback = true;
  const Plan* plan = self->plan;
  int refused_index;
  const int refused = check_arguments(self, args, nargs, views, refused_index);
  if (refused != -1) {
    if (refused == -2)
      fallback = false;
    else
      note_refusal(self, refused, refused_index);
    return nullptr;
  }
  // After check_arguments: each tensor parameter is a plain tensor.
  if (const int k = ties ? broken_tie(plan, args, views, *ties) : -1; k >= 0) {
    note_refusal(self, kRefusedArgument, (*ties)[k].b);
    return nullptr;
  }
  const auto& r = plan->result;
  const bool reshaped = result_sizes && r.first == kFresh;
  if (reinterpret_cast<EntryCall*>(self->entry)->nsyms)
    return run_dynamic_plan(self, args, views, result_sizes, fallback);
  std::vector<at::Tensor> fresh;
  fresh.reserve(plan->fresh.size());
  for (size_t k = 0; k < plan->fresh.size(); ++k) {
    const auto& f = plan->fresh[k];
    const bool resized = reshaped && r.second == static_cast<int>(k);
    fresh.push_back(fresh_tensor(resized ? *result_sizes : f.sizes, f.dtype));
  }
  EntryCall* entry = reinterpret_cast<EntryCall*>(self->entry);
  const auto& specs = *entry->specs;
  Ints pointers(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) {
    const auto& s = plan->sources[i];
    const bool viewed = s.first == kParam ? views && (*views)[s.second].set
                                          : reshaped && r.second == s.second;
    const at::Tensor& t =
        s.first == kParam ? THPVariable_Unpack(args[s.second]) : fresh[s.second];
    // A viewed tensor was checked above (or allocated) with its own sizes:
    // contiguous with the entry's number of elements (validate checked).
    const Ints own_sizes = viewed ? Ints(t.sizes().begin(), t.sizes().end()) : Ints();
    const Ints own_strides = viewed ? contiguous_strides(own_sizes) : Ints();
    if (!tensor_matches(t, specs[i].dtype, viewed ? own_sizes : specs[i].sizes,
                        viewed ? own_strides : specs[i].strides, entry->alignment,
                        pointers[i])) {
      note_refusal(self, kRefusedEntryArg, static_cast<int>(i));
      return nullptr;
    }
  }
  // ``args`` (owned by our caller) and ``fresh`` keep the tensors alive.
  if (!call_entry(entry, pointers)) {
    note_refusal(self, kRefusedAliasing, -1);
    return nullptr;
  }
  fallback = false;
  ++self->native_calls;
  if (r.second < 0) Py_RETURN_NONE;
  if (r.first == kParam) {
    Py_INCREF(args[r.second]);
    return args[r.second];
  }
  return THPVariable_Wrap(std::move(fresh[r.second]));
}

PyObject* KernelRun_call(KernelRun* self, PyObject* args, PyObject* kwargs) {
  HANDLE_TH_ERRORS
  if (!initialized(self->general, "KernelRun")) return nullptr;
  if (!g_enabled) return PyObject_Call(self->general, args, kwargs);
  const bool keywords = kwargs && PyDict_Size(kwargs);
  if (self->state == kPlanned && !keywords) {
    bool fallback;
    PyObject* result = run_plan(self, &PyTuple_GET_ITEM(args, 0), PyTuple_GET_SIZE(args),
                                nullptr, nullptr, fallback);
    if (result || !fallback) return result;
  }
  if (self->state != kUnplanned || keywords) return PyObject_Call(self->general, args, kwargs);
  // The first call: the planner runs it (general path) and may install a
  // plan; one that raises leaves the next call to plan.
  self->state = kPlanning;
  PyObject* head = PyTuple_Pack(1, reinterpret_cast<PyObject*>(self));
  PyObject* planner_args = head ? PySequence_Concat(head, args) : nullptr;
  Py_XDECREF(head);
  PyObject* result =
      planner_args ? PyObject_Call(self->planner, planner_args, nullptr) : nullptr;
  Py_XDECREF(planner_args);
  if (self->state == kPlanning) self->state = result && !self->retry ? kNoPlan : kUnplanned;
  self->retry = false;
  return result;
  END_HANDLE_TH_ERRORS
}

// install(entry, hooks, params, sources, fresh, result), arguments checked by
// the caller (driver._plan): params [(kind, dtype or value, sizes, strides)]
// (kFunction: (kind, function, cell kinds, cell contents)),
// sources [(kind, index)], fresh [(dtype, sizes[, symbols])], result (kind,
// index), index -1 for None. With runtime sizes (an EntryCall with symbols),
// a tensor parameter's sizes may hold -1 (any size above 0, contiguous; the
// entry's symbols bind it), and a fresh tensor's -1 sizes are the values of
// its symbols.
PyObject* KernelRun_install(KernelRun* self, PyObject* args) {
  PyObject *entry, *hooks, *params, *sources, *fresh;
  int result_kind, result_index;
  if (!PyArg_ParseTuple(args, "O!O!O!O!O!(ii)", &EntryCallType, &entry, &PyTuple_Type,
                        &hooks, &PyList_Type, &params, &PyList_Type, &sources,
                        &PyList_Type, &fresh, &result_kind, &result_index))
    return nullptr;
  if (self->state != kPlanning || PyTuple_GET_SIZE(hooks) != 3 ||
      !reinterpret_cast<EntryCall*>(entry)->specs ||
      PyList_GET_SIZE(sources) !=
          static_cast<Py_ssize_t>(reinterpret_cast<EntryCall*>(entry)->specs->size())) {
    PyErr_SetString(PyExc_RuntimeError, "KernelRun.install: not planning or bad plan");
    return nullptr;
  }
  auto* plan = new Plan();
  bool ok = true;
  for (Py_ssize_t i = 0; ok && i < PyList_GET_SIZE(params); ++i) {
    Param p{};
    PyObject *value, *sizes, *strides;
    ok = PyArg_ParseTuple(PyList_GET_ITEM(params, i), "iOOO", &p.kind, &value, &sizes,
                          &strides);
    if (ok && p.kind == kTensor) {
      ok = read_dtype(value, p.dtype) && read_ints(sizes, p.sizes) &&
          read_ints(strides, p.strides);
    } else if (ok) {
      Py_INCREF(value);
      p.value = value;
      if (p.kind == kFunction) {
        ok = PyFunction_Check(value) && PyTuple_Check(strides) && read_ints(sizes, p.sizes) &&
            static_cast<Py_ssize_t>(p.sizes.size()) == PyTuple_GET_SIZE(strides);
        Py_INCREF(strides);
        p.cells = strides;
        if (!ok && !PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "bad function param");
      }
    }
    plan->params.push_back(std::move(p));
  }
  const auto& entry_specs = *reinterpret_cast<EntryCall*>(entry)->specs;
  for (Py_ssize_t i = 0; ok && i < PyList_GET_SIZE(sources); ++i) {
    std::pair<int, int> s;
    ok = PyArg_ParseTuple(PyList_GET_ITEM(sources, i), "ii", &s.first, &s.second);
    // Exactly the entry's runtime scalars take their symbol's value.
    if (ok && (s.first == kSymbol) != entry_specs[i].scalar) {
      PyErr_SetString(PyExc_ValueError, "a runtime scalar's source must be its symbol");
      ok = false;
    }
    plan->sources.push_back(s);
  }
  for (Py_ssize_t i = 0; ok && i < PyList_GET_SIZE(fresh); ++i) {
    Fresh f;
    PyObject *dtype, *sizes, *syms = nullptr;
    ok = PyArg_ParseTuple(PyList_GET_ITEM(fresh, i), "OO|O", &dtype, &sizes, &syms) &&
        read_dtype(dtype, f.dtype) && read_ints(sizes, f.sizes);
    if (ok && syms) {
      ok = read_ints(syms, f.syms) && f.syms.size() == f.sizes.size();
      const int nsyms = reinterpret_cast<EntryCall*>(entry)->nsyms;
      for (size_t d = 0; ok && d < f.sizes.size(); ++d)
        ok = (f.sizes[d] == -1) == (f.syms[d] >= 0) && f.syms[d] < nsyms;
    } else if (ok) {
      f.syms.assign(f.sizes.size(), -1);
      ok = std::find(f.sizes.begin(), f.sizes.end(), -1) == f.sizes.end();
    }
    if (!ok && !PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "bad fresh tensor");
    plan->fresh.push_back(std::move(f));
  }
  if (!ok) {
    free_plan(plan);
    return nullptr;
  }
  plan->result = {result_kind, result_index};
  Py_INCREF(entry);
  Py_INCREF(hooks);
  self->entry = entry;
  self->hooks = hooks;
  self->plan = plan;
  self->state = kPlanned;
  Py_RETURN_NONE;
}

PyObject* KernelRun_planned(KernelRun* self, void*) {
  return PyBool_FromLong(self->state == kPlanned);
}

PyObject* KernelRun_general(KernelRun* self, void*) {
  if (!initialized(self->general, "KernelRun")) return nullptr;
  Py_INCREF(self->general);
  return self->general;
}

PyObject* KernelRun_native_calls(KernelRun* self, void*) {
  return PyLong_FromUnsignedLongLong(self->native_calls);
}

// refusals -> (count per Refusal, ...)
PyObject* KernelRun_refusals(KernelRun* self, void*) {
  PyObject* out = PyTuple_New(kRefusalKinds);
  for (int i = 0; out && i < kRefusalKinds; ++i)
    PyTuple_SET_ITEM(out, i, PyLong_FromUnsignedLongLong(self->refusals[i]));
  return out;
}

// last_refusal -> (Refusal, index) or None
PyObject* KernelRun_last_refusal(KernelRun* self, void*) {
  if (self->last_refusal < 0) Py_RETURN_NONE;
  return Py_BuildValue("(ii)", self->last_refusal, self->last_refusal_index);
}

// check(*args) -> None if the plan's checks on the arguments pass (a call may still
// be refused on allocation-dependent checks), else (Refusal, index). Runs
// nothing, records nothing. For explain(): no plan installed raises.
PyObject* KernelRun_check(KernelRun* self, PyObject* args) {
  HANDLE_TH_ERRORS
  if (self->state != kPlanned) {
    PyErr_SetString(PyExc_RuntimeError, "KernelRun.check: no plan installed");
    return nullptr;
  }
  int index;
  const int refused = check_arguments(self, &PyTuple_GET_ITEM(args, 0),
                                      PyTuple_GET_SIZE(args), nullptr, index);
  if (refused == -2) return nullptr;
  if (refused == -1) Py_RETURN_NONE;
  return Py_BuildValue("(ii)", refused, index);
  END_HANDLE_TH_ERRORS
}

// --------------------------------------------------------------------------
// PreparedRun: every call re-checks everything the KernelRun checks, plus
// that the bound kernel still runs that KernelRun and that the sizes the
// kernel's trace assumed equal are.

struct PreparedRun {
  PyObject_HEAD
  KernelRun* run;
  PyObject* bound;     // the BoundKernel: its _run must still be ``run``
  PyObject* args;      // tuple: the bound arguments (None at varying positions)
  PyObject* fallback;  // fallback(*varying)
  std::vector<int>* varying;
  std::vector<View>* views;  // one per argument
  Ints* result_sizes;        // or nullptr
  std::vector<Tie>* ties;
  int valid;                 // the views fit the plan: -1 not yet checked
};

PyTypeObject PreparedRunType = {PyVarObject_HEAD_INIT(nullptr, 0)};

int PreparedRun_traverse(PreparedRun* self, visitproc visit, void* arg) {
  Py_VISIT(self->run);
  Py_VISIT(self->bound);
  Py_VISIT(self->args);
  Py_VISIT(self->fallback);
  return 0;
}

int PreparedRun_clear(PreparedRun* self) {
  Py_CLEAR(self->run);
  Py_CLEAR(self->bound);
  Py_CLEAR(self->args);
  Py_CLEAR(self->fallback);
  return 0;
}

void PreparedRun_dealloc(PreparedRun* self) {
  PyObject_GC_UnTrack(self);
  PreparedRun_clear(self);
  delete self->varying;
  delete self->views;
  delete self->result_sizes;
  delete self->ties;
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

// The views and result sizes fit the plan: each viewed parameter is a
// contiguous tensor of the same element count, taken by the entry as is and
// not returned; the result is a fresh tensor of the same element count.
bool validate(const PreparedRun* self) {
  const Plan* plan = self->run->plan;
  const auto& views = *self->views;
  if (views.size() != plan->params.size()) return false;
  const auto& specs = *reinterpret_cast<EntryCall*>(self->run->entry)->specs;
  auto open = [](const Ints& sizes) {
    return std::count(sizes.begin(), sizes.end(), -1);
  };
  for (size_t i = 0; i < views.size(); ++i) {
    if (!views[i].set) continue;
    const Param& p = plan->params[i];
    if (p.kind != kTensor ||
        (plan->result.first == kParam && plan->result.second == static_cast<int>(i)))
      return false;
    // A parameter with a runtime size: one, found from the view's count per
    // call (run_dynamic_plan), and contiguous (no row stride); views of a
    // static one are static.
    if (open(p.sizes) ? open(p.sizes) != 1 || !p.strides.empty()
                      : open(views[i].sizes) || p.strides != contiguous_strides(p.sizes) ||
                            numel(p.sizes) != numel(views[i].sizes))
      return false;
    for (size_t j = 0; j < specs.size(); ++j) {
      const auto& s = plan->sources[j];
      if (s.first == kParam && s.second == static_cast<int>(i) && specs[j].sizes != p.sizes)
        return false;
    }
  }
  const auto& r = plan->result;
  if (!self->result_sizes) return true;
  if (r.first != kFresh || r.second < 0) return false;
  const Ints& planned = plan->fresh[r.second].sizes;
  return open(planned) ? open(*self->result_sizes) <= 1
                       : !open(*self->result_sizes) &&
          numel(planned) == numel(*self->result_sizes);
}

// Runs the prepared call natively for the varying arguments ``v``. Returns a new
// reference, or nullptr with ``fallback`` set if the call must take the fallback
// (nullptr without it: a Python error).
PyObject* run_prepared(PreparedRun* self, PyObject* const* v, size_t count, bool& fallback) {
  const auto& varying = *self->varying;
  KernelRun* run = self->run;
  fallback = false;
  if (!initialized(self->fallback, "PreparedRun")) return nullptr;
  fallback = true;
  if (!g_enabled || run->state != kPlanned || count != varying.size()) return nullptr;
  PyObject* current = PyObject_GetAttr(self->bound, g_run);
  if (!current) {
    fallback = false;
    return nullptr;
  }
  const bool same = current == reinterpret_cast<PyObject*>(run);
  Py_DECREF(current);
  if (!same) return nullptr;
  if (self->valid < 0) self->valid = validate(self);
  if (!self->valid) return nullptr;
  const Py_ssize_t nargs = PyTuple_GET_SIZE(self->args);
  std::vector<PyObject*> array(nargs);
  for (Py_ssize_t i = 0; i < nargs; ++i) array[i] = PyTuple_GET_ITEM(self->args, i);
  for (size_t k = 0; k < varying.size(); ++k) array[varying[k]] = v[k];
  return run_plan(run, array.data(), nargs, self->views, self->result_sizes, fallback,
                  self->ties);
}

PyObject* PreparedRun_call(PreparedRun* self, PyObject* vargs, PyObject* kwargs) {
  HANDLE_TH_ERRORS
  if (!initialized(self->fallback, "PreparedRun")) return nullptr;
  if (!(kwargs && PyDict_Size(kwargs))) {
    bool fallback;
    PyObject* result =
        run_prepared(self, &PyTuple_GET_ITEM(vargs, 0), PyTuple_GET_SIZE(vargs), fallback);
    if (result || !fallback) return result;
  }
  return PyObject_Call(self->fallback, vargs, kwargs);
  END_HANDLE_TH_ERRORS
}

PyObject* PreparedRun_native_calls(PreparedRun* self, void*) {
  if (!initialized(self->run, "PreparedRun")) return nullptr;
  return PyLong_FromUnsignedLongLong(self->run->native_calls);
}

// prepare(bound, args, varying, views, result_sizes, fallback[, ties]) ->
// PreparedRun; views: one sizes tuple or None per varying position; ties:
// [(a, da, b, db)], parameter a's size in dim da equals b's in db.
PyObject* KernelRun_prepare(KernelRun* self, PyObject* a) {
  PyObject *bound, *args, *varying, *views, *result_sizes, *fallback, *tie_list = nullptr;
  if (!initialized(self->general, "KernelRun") ||
      !PyArg_ParseTuple(a, "OO!OOOO|O", &bound, &PyTuple_Type, &args, &varying, &views,
                        &result_sizes, &fallback, &tie_list))
    return nullptr;
  Ints positions, sizes;
  if (!read_ints(varying, positions) ||
      (result_sizes != Py_None && !read_ints(result_sizes, sizes)))
    return nullptr;
  const Py_ssize_t nargs = PyTuple_GET_SIZE(args);
  std::vector<View> view_list(nargs);
  PyObject* fv = PySequence_Fast(views, "views");
  if (!fv) return nullptr;
  bool ok = PySequence_Fast_GET_SIZE(fv) == static_cast<Py_ssize_t>(positions.size());
  for (size_t k = 0; ok && k < positions.size(); ++k) {
    ok = positions[k] >= 0 && positions[k] < nargs;
    PyObject* v = ok ? PySequence_Fast_GET_ITEM(fv, k) : Py_None;
    if (ok && v != Py_None) {
      View& view = view_list[positions[k]];
      ok = read_ints(v, view.sizes);
      view.strides = contiguous_strides(view.sizes);
      view.set = true;
    }
  }
  Py_DECREF(fv);
  if (!ok) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "prepare: bad views");
    return nullptr;
  }
  std::vector<Tie> ties;
  PyObject* ft = tie_list && tie_list != Py_None ? PySequence_Fast(tie_list, "ties") : nullptr;
  if (tie_list && tie_list != Py_None && !ft) return nullptr;
  for (Py_ssize_t k = 0; ok && ft && k < PySequence_Fast_GET_SIZE(ft); ++k) {
    Tie tie;
    ok = PyArg_ParseTuple(PySequence_Fast_GET_ITEM(ft, k), "iiii", &tie.a, &tie.da, &tie.b,
                          &tie.db) &&
        tie.a >= 0 && tie.a < nargs && tie.b >= 0 && tie.b < nargs && tie.da >= 0 &&
        tie.db >= 0;
    ties.push_back(tie);
  }
  Py_XDECREF(ft);
  if (!ok) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "prepare: bad ties");
    return nullptr;
  }
  auto* out = PyObject_GC_New(PreparedRun, &PreparedRunType);
  if (!out) return nullptr;
  for (PyObject* o : {reinterpret_cast<PyObject*>(self), bound, args, fallback}) Py_INCREF(o);
  out->run = self;
  out->bound = bound;
  out->args = args;
  out->fallback = fallback;
  out->varying = new std::vector<int>(positions.begin(), positions.end());
  out->views = new std::vector<View>(std::move(view_list));
  out->result_sizes = result_sizes == Py_None ? nullptr : new Ints(std::move(sizes));
  out->ties = new std::vector<Tie>(std::move(ties));
  out->valid = -1;
  PyObject_GC_Track(out);
  return reinterpret_cast<PyObject*>(out);
}

// --------------------------------------------------------------------------
// PreparedSequence: calls run one after another over a table of values (slots):
// held ones, the call's own arguments and results of earlier calls. That every slot a
// call reads has a value by then is the maker's part (driver.prepared_sequence); each
// PreparedRun checks its arguments on every call, as when called alone.

struct SequenceCall {
  PyObject* call;        // a PreparedRun, or any callable
  PyObject* fallback;    // fallback(*args) if a PreparedRun can't run; nullptr: its own
  std::vector<int> args;  // slots
  int result;            // slot, -1: dropped
};

struct PreparedSequence {
  PyObject_HEAD
  PyObject* values;  // tuple: the held values (None in other slots)
  std::vector<SequenceCall>* calls;
  std::vector<int>* varying;  // slots of the call's arguments
  std::vector<int>* results;  // slots returned, as a tuple
};

PyTypeObject PreparedSequenceType = {PyVarObject_HEAD_INIT(nullptr, 0)};

int PreparedSequence_traverse(PreparedSequence* self, visitproc visit, void* arg) {
  Py_VISIT(self->values);
  if (self->calls)
    for (auto& c : *self->calls) {
      Py_VISIT(c.call);
      Py_VISIT(c.fallback);
    }
  return 0;
}

int PreparedSequence_clear(PreparedSequence* self) {
  Py_CLEAR(self->values);
  std::vector<SequenceCall>* calls = self->calls;
  self->calls = nullptr;
  if (calls)
    for (auto& c : *calls) {
      Py_XDECREF(c.call);
      Py_XDECREF(c.fallback);
    }
  delete calls;
  return 0;
}

void PreparedSequence_dealloc(PreparedSequence* self) {
  PyObject_GC_UnTrack(self);
  PreparedSequence_clear(self);
  delete self->varying;
  delete self->results;
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

// The slots of one call, each owning a reference.
struct Slots {
  std::vector<PyObject*> at;
  explicit Slots(PyObject* values) : at(PyTuple_GET_SIZE(values)) {
    for (size_t i = 0; i < at.size(); ++i) {
      at[i] = PyTuple_GET_ITEM(values, i);
      Py_INCREF(at[i]);
    }
  }
  ~Slots() {
    for (PyObject* o : at) Py_DECREF(o);
  }
  Slots(const Slots&) = delete;
  Slots& operator=(const Slots&) = delete;
  void set(int slot, PyObject* owned) {
    PyObject* old = at[slot];
    at[slot] = owned;
    Py_DECREF(old);
  }
};

PyObject* PreparedSequence_call(PreparedSequence* self, PyObject* vargs, PyObject* kwargs) {
  HANDLE_TH_ERRORS
  if (!initialized(self->calls, "PreparedSequence")) return nullptr;
  const auto& varying = *self->varying;
  if ((kwargs && PyDict_Size(kwargs)) ||
      PyTuple_GET_SIZE(vargs) != static_cast<Py_ssize_t>(varying.size())) {
    PyErr_Format(PyExc_TypeError, "the sequence takes %zu positional arguments", varying.size());
    return nullptr;
  }
  Slots slots(self->values);
  for (size_t k = 0; k < varying.size(); ++k)
    slots.set(varying[k], Py_NewRef(PyTuple_GET_ITEM(vargs, k)));
  std::vector<PyObject*> args;
  for (const SequenceCall& c : *self->calls) {
    args.clear();
    for (int slot : c.args) args.push_back(slots.at[slot]);
    PyObject* call = c.call;
    PyObject* result = nullptr;
    if (Py_TYPE(call) == &PreparedRunType) {
      bool fallback;
      auto* prepared = reinterpret_cast<PreparedRun*>(call);
      result = run_prepared(prepared, args.data(), args.size(), fallback);
      if (!result && !fallback) return nullptr;
      if (!result) call = c.fallback ? c.fallback : prepared->fallback;
    }
    if (!result) result = PyObject_Vectorcall(call, args.data(), args.size(), nullptr);
    if (!result) return nullptr;
    if (c.result >= 0)
      slots.set(c.result, result);
    else
      Py_DECREF(result);
  }
  PyObject* out = PyTuple_New(self->results->size());
  if (!out) return nullptr;
  for (size_t k = 0; k < self->results->size(); ++k)
    PyTuple_SET_ITEM(out, k, Py_NewRef(slots.at[(*self->results)[k]]));
  return out;
  END_HANDLE_TH_ERRORS
}

// Reads slot numbers below ``count``.
bool read_slots(PyObject* seq, size_t count, std::vector<int>& out) {
  Ints slots;
  if (!read_ints(seq, slots)) return false;
  for (int64_t slot : slots) {
    if (slot < 0 || slot >= static_cast<int64_t>(count)) {
      PyErr_Format(PyExc_ValueError, "prepared sequence: slot %lld does not exist",
                   static_cast<long long>(slot));
      return false;
    }
    out.push_back(static_cast<int>(slot));
  }
  return true;
}

// PreparedSequence(values, calls, varying, results): values a tuple, one per slot,
// None where a call sets it; calls ((call, args, result, fallback or None), ...).
PyObject* PreparedSequence_new(PyTypeObject* type, PyObject* a, PyObject* kwargs) {
  HANDLE_TH_ERRORS
  PyObject *values, *call_list, *varying_list, *result_list;
  if ((kwargs && PyDict_Size(kwargs)) ||
      !PyArg_ParseTuple(a, "O!O!OO", &PyTuple_Type, &values, &PyTuple_Type, &call_list,
                        &varying_list, &result_list)) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "PreparedSequence: no keywords");
    return nullptr;
  }
  const size_t count = PyTuple_GET_SIZE(values);
  std::vector<int> varying, results;
  if (!read_slots(varying_list, count, varying) || !read_slots(result_list, count, results))
    return nullptr;
  std::vector<SequenceCall> calls;
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(call_list); ++i) {
    SequenceCall c;
    PyObject* arg_slots;
    PyObject* item = PyTuple_GET_ITEM(call_list, i);
    if (!PyTuple_Check(item)) {
      PyErr_SetString(PyExc_TypeError, "PreparedSequence: a call is a tuple");
      return nullptr;
    }
    if (!PyArg_ParseTuple(item, "OOiO", &c.call, &arg_slots, &c.result, &c.fallback) ||
        !read_slots(arg_slots, count, c.args))
      return nullptr;
    if (c.fallback == Py_None) c.fallback = nullptr;
    if (!PyCallable_Check(c.call) || (c.fallback && !PyCallable_Check(c.fallback)) ||
        c.result < -1 || c.result >= static_cast<int>(count)) {
      PyErr_Format(PyExc_ValueError, "prepared sequence: bad call %zd", i);
      return nullptr;
    }
    // It would take its fallback on every call.
    if (Py_TYPE(c.call) == &PreparedRunType &&
        reinterpret_cast<PreparedRun*>(c.call)->varying->size() != c.args.size()) {
      PyErr_Format(PyExc_ValueError,
                   "prepared sequence: call %zd has %zu arguments, not the prepared call's %zu",
                   i, c.args.size(), reinterpret_cast<PreparedRun*>(c.call)->varying->size());
      return nullptr;
    }
    calls.push_back(std::move(c));
  }
  auto* self = reinterpret_cast<PreparedSequence*>(type->tp_alloc(type, 0));
  if (!self) return nullptr;
  for (auto& c : calls) {
    Py_INCREF(c.call);
    Py_XINCREF(c.fallback);
  }
  self->values = Py_NewRef(values);
  self->calls = new std::vector<SequenceCall>(std::move(calls));
  self->varying = new std::vector<int>(std::move(varying));
  self->results = new std::vector<int>(std::move(results));
  return reinterpret_cast<PyObject*>(self);
  END_HANDLE_TH_ERRORS
}

// retry(): called by the planner during a first call that records no plan for a
// reason of that call only (its strides, an empty dim): the next call plans.
PyObject* KernelRun_retry(KernelRun* self, PyObject*) {
  if (self->state == kPlanning) self->retry = true;
  Py_RETURN_NONE;
}

PyMethodDef KernelRun_methods[] = {
    {"retry", reinterpret_cast<PyCFunction>(KernelRun_retry), METH_NOARGS,
     "during planning: record no plan now, plan on the next call"},
    {"install", reinterpret_cast<PyCFunction>(KernelRun_install), METH_VARARGS,
     "install the plan (from the planner)"},
    {"prepare", reinterpret_cast<PyCFunction>(KernelRun_prepare), METH_VARARGS,
     "prepare(bound, args, varying, views, result_sizes, fallback[, ties]) -> PreparedRun"},
    {"check", reinterpret_cast<PyCFunction>(KernelRun_check), METH_VARARGS,
     "check(*args) -> None or (refusal, index): the plan's checks, running nothing"},
    {nullptr, nullptr, 0, nullptr}};

PyGetSetDef KernelRun_getset[] = {
    {"planned", reinterpret_cast<getter>(KernelRun_planned), nullptr, "a plan is installed", nullptr},
    {"general", reinterpret_cast<getter>(KernelRun_general), nullptr, "the Python run", nullptr},
    {"native_calls", reinterpret_cast<getter>(KernelRun_native_calls), nullptr,
     "the number of calls that ran natively", nullptr},
    {"refusals", reinterpret_cast<getter>(KernelRun_refusals), nullptr,
     "planned calls sent to the general path, per check", nullptr},
    {"last_refusal", reinterpret_cast<getter>(KernelRun_last_refusal), nullptr,
     "(check, index) of the latest refusal, or None", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr}};

PyGetSetDef PreparedRun_getset[] = {
    {"native_calls", reinterpret_cast<getter>(PreparedRun_native_calls), nullptr,
     "native calls of the underlying KernelRun", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr}};

PyObject* set_enabled(PyObject*, PyObject* value) {
  const int enabled = PyObject_IsTrue(value);
  if (enabled < 0) return nullptr;
  g_enabled = enabled;
  Py_RETURN_NONE;
}

PyObject* set_fresh_allocator(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs != 2) {
    PyErr_SetString(PyExc_TypeError, "set_fresh_allocator(allocator or None, min_bytes)");
    return nullptr;
  }
  const size_t min_bytes = PyLong_AsSize_t(args[1]);
  if (PyErr_Occurred()) return nullptr;
  PyObject* old = g_fresh_allocator;
  g_fresh_allocator = args[0] == Py_None ? nullptr : Py_NewRef(args[0]);
  g_fresh_min_bytes = min_bytes;
  Py_XDECREF(old);
  Py_RETURN_NONE;
}

PyMethodDef module_methods[] = {
    {"set_enabled", set_enabled, METH_O, "turn the native paths on or off (every call)"},
    {"set_fresh_allocator", reinterpret_cast<PyCFunction>(reinterpret_cast<void*>(set_fresh_allocator)),
     METH_FASTCALL, "the allocator of fresh tensors of min_bytes or more"},
    {nullptr, nullptr, 0, nullptr}};

PyModuleDef module_def = {PyModuleDef_HEAD_INIT, "_helion_mlir_native", nullptr, -1,
                          module_methods};

void set_type(PyTypeObject& type, const char* name, size_t size, destructor dealloc) {
  type.tp_name = name;
  type.tp_basicsize = static_cast<Py_ssize_t>(size);
  type.tp_flags = Py_TPFLAGS_DEFAULT;
  type.tp_dealloc = dealloc;
}

// The garbage collector finds cycles through the type's objects: a layer, its prepared
// calls and their fallbacks, which hold the layer.
template <typename T>
void set_collected(PyTypeObject& type, int (*traverse)(T*, visitproc, void*), int (*clear)(T*)) {
  type.tp_flags |= Py_TPFLAGS_HAVE_GC;
  type.tp_free = PyObject_GC_Del;
  type.tp_traverse = reinterpret_cast<traverseproc>(traverse);
  type.tp_clear = reinterpret_cast<inquiry>(clear);
}

}  // namespace

PyMODINIT_FUNC PyInit__helion_mlir_native(void) {
  set_type(EntryCallType, "_helion_mlir_native.EntryCall", sizeof(EntryCall),
           reinterpret_cast<destructor>(EntryCall_dealloc));
  EntryCallType.tp_new = PyType_GenericNew;
  EntryCallType.tp_init = reinterpret_cast<initproc>(EntryCall_init);
  EntryCallType.tp_methods = EntryCall_methods;
  EntryCallType.tp_getset = EntryCall_getset;
  set_type(KernelRunType, "_helion_mlir_native.KernelRun", sizeof(KernelRun),
           reinterpret_cast<destructor>(KernelRun_dealloc));
  set_collected(KernelRunType, KernelRun_traverse, KernelRun_clear);
  KernelRunType.tp_new = PyType_GenericNew;
  KernelRunType.tp_init = reinterpret_cast<initproc>(KernelRun_init);
  KernelRunType.tp_call = reinterpret_cast<ternaryfunc>(KernelRun_call);
  KernelRunType.tp_methods = KernelRun_methods;
  KernelRunType.tp_getset = KernelRun_getset;
  // No tp_new: made only by KernelRun.prepare.
  set_type(PreparedRunType, "_helion_mlir_native.PreparedRun", sizeof(PreparedRun),
           reinterpret_cast<destructor>(PreparedRun_dealloc));
  set_collected(PreparedRunType, PreparedRun_traverse, PreparedRun_clear);
  PreparedRunType.tp_call = reinterpret_cast<ternaryfunc>(PreparedRun_call);
  PreparedRunType.tp_getset = PreparedRun_getset;
  set_type(PreparedSequenceType, "_helion_mlir_native.PreparedSequence",
           sizeof(PreparedSequence), reinterpret_cast<destructor>(PreparedSequence_dealloc));
  set_collected(PreparedSequenceType, PreparedSequence_traverse, PreparedSequence_clear);
  PreparedSequenceType.tp_new = PreparedSequence_new;
  PreparedSequenceType.tp_call = reinterpret_cast<ternaryfunc>(PreparedSequence_call);
  g_prepare_call = PyUnicode_InternFromString("prepare_call");
  g_finish_call = PyUnicode_InternFromString("finish_call");
  g_run = PyUnicode_InternFromString("_run");
  if (!g_prepare_call || !g_finish_call || !g_run) return nullptr;
  if (PyType_Ready(&EntryCallType) < 0 || PyType_Ready(&KernelRunType) < 0 ||
      PyType_Ready(&PreparedRunType) < 0 || PyType_Ready(&PreparedSequenceType) < 0)
    return nullptr;
  PyObject* m = PyModule_Create(&module_def);
  if (!m) return nullptr;
  for (auto [name, type] : {std::pair{"EntryCall", &EntryCallType},
                            std::pair{"KernelRun", &KernelRunType},
                            std::pair{"PreparedRun", &PreparedRunType},
                            std::pair{"PreparedSequence", &PreparedSequenceType}}) {
    Py_INCREF(type);
    PyModule_AddObject(m, name, reinterpret_cast<PyObject*>(type));
  }
  return m;
}
