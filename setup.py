from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    ext_modules=[
        CUDAExtension(
            "actionpipe._kv_ops",
            ["actionpipe/csrc/kv_ops.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "--use_fast_math"]},
        ),
        CUDAExtension("actionpipe._cublaslt", ["actionpipe/csrc/cublaslt.cpp"], libraries=["cublasLt"]),
    ],
    cmdclass={"build_ext": BuildExtension},
)
