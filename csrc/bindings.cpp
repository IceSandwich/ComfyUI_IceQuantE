#include <Python.h>
#include <torch/extension.h>

extern "C" PyMODINIT_FUNC PyInit_icequante_cuda_ext(void)
{
    static struct PyModuleDef module_def = {
        PyModuleDef_HEAD_INIT,
        "icequante_cuda_ext", /* name of module */
        NULL, /* module documentation, may be NULL */
        -1,   /* size of per-interpreter state of the module,
                    or -1 if the module keeps state in global variables. */
        NULL, /* methods */
        NULL,
        NULL,
        NULL,
        NULL,
    };
    return PyModule_Create(&module_def);
}

namespace icequante
{
    TORCH_LIBRARY(icequante, m)
    {
        m.def("transpose_packed_nvfp4_with_2dscale(Tensor values, int rows, int cols) -> Tensor");
    }
}