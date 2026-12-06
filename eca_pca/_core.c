/* The binding: CPython's limited API (one abi3 wheel for 3.11+), arrays taken through the buffer protocol without a
   copy and without numpy's C API, the GIL released while the engine runs.
   run(indptr, indices, data, n, G, keep, k, mode, threads, out) -> True, or False if X is not canonical (a row's
   indices not strictly increasing: the caller sorts, sums duplicates and calls again), or a str: out is the result
   and the str a warning for the caller; ValueError / RuntimeError. */
#define PY_SSIZE_T_CLEAN
#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x030B0000
#endif
#include <Python.h>
#include <stdint.h>

/* The same binding is built twice: _core (engine for x86-64-v3) and _core_v4 (x86-64-v4; its ep_init refuses CPUs
   without AVX512-FP16). Two modules, not two engines in one: each .so keeps its own copies of the inline and template
   code, so no AVX-512 copy can stand in for the other's; linked -Bsymbolic (setup.py), so neither can the other's
   ep_init/ep_run when the modules are loaded RTLD_GLOBAL. */
#ifndef EP_MOD
#define EP_MOD _core
#endif
#define STR_(x) #x
#define STR(x) STR_(x)
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)

const char* ep_init(void);
int ep_run(int64_t, int64_t, int64_t, const void*, int, const void*, int, const void*, int, const uint8_t*, int, int,
           int, float*, char*, int);

/* 1-D C-contiguous buffer of an allowed element type: returns its itemsize, 0 (with an exception) if not */
static int get(PyObject* o, Py_buffer* b, int writable, const char* kinds, const char* what) {
    if (PyObject_GetBuffer(o, b, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0)) < 0) return 0;
    const char* f = b->format ? b->format : "B";
    if (*f == '<' || *f == '=' || *f == '@') ++f;
    for (const char* k = kinds; *k; ++k)
        if (f[0] == *k && f[1] == 0) return (int)b->itemsize;
    PyBuffer_Release(b);
    PyErr_Format(PyExc_TypeError, "%s: element type '%s' not supported", what, f);
    return 0;
}

static PyObject* run(PyObject* self, PyObject* const* a, Py_ssize_t na) {
    if (na != 10) {
        PyErr_SetString(PyExc_TypeError, "run(indptr, indices, data, n, G, keep, k, mode, threads, out)");
        return NULL;
    }
    Py_buffer b[5];
    int s[5], m = 0;
    static const char* kinds[5] = {"ilq", "ilq", "fd", "?B", "f"};
    static const char* what[5] = {"indptr", "indices", "data", "keep", "out"};
    static const int arg[5] = {0, 1, 2, 5, 9};
    for (; m < 5; ++m)
        if (!(s[m] = get(a[arg[m]], &b[m], m == 4, kinds[m], what[m]))) goto fail;
    long long n = PyLong_AsLongLong(a[3]), G = PyLong_AsLongLong(a[4]);
    int k = PyLong_AsLong(a[6]), mode = PyLong_AsLong(a[7]), threads = PyLong_AsLong(a[8]);
    if (PyErr_Occurred()) goto fail;
    if (b[0].len / s[0] != n + 1 || b[1].len / s[1] != b[2].len / s[2] || b[3].len != G || b[4].len != n * k * 4) {
        PyErr_SetString(PyExc_ValueError, "inconsistent array lengths");
        goto fail;
    }
    char err[256] = "";
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = ep_run(n, G, b[1].len / s[1], b[0].buf, s[0] == 8, b[1].buf, s[1] == 8, b[2].buf, s[2] == 8,
                (const uint8_t*)b[3].buf, k, mode, threads, (float*)b[4].buf, err, sizeof err);
    Py_END_ALLOW_THREADS
    for (int i = 0; i < 5; ++i) PyBuffer_Release(&b[i]);
    if (rc == 3) Py_RETURN_FALSE;
    if (rc == 4) return PyUnicode_FromString(err);
    if (rc) {
        PyErr_SetString(rc == 2 ? PyExc_ValueError : PyExc_RuntimeError, err);
        return NULL;
    }
    Py_RETURN_TRUE;
fail:
    while (m-- > 0) PyBuffer_Release(&b[m]);
    return NULL;
}

static PyMethodDef methods[] = {{"run", (PyCFunction)(void (*)(void))run, METH_FASTCALL, NULL}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, STR(EP_MOD), NULL, -1, methods};

PyMODINIT_FUNC CAT(PyInit_, EP_MOD)(void) {
    const char* e = ep_init();
    if (e) {
        PyErr_SetString(PyExc_ImportError, e);
        return NULL;
    }
    return PyModule_Create(&module);
}
