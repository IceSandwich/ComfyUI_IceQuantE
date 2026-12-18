
from torch.utils.cpp_extension import load
from pathlib import Path
import os
import torch
import logging

EXT_NAME = "icequante_cuda_ext"
DEBUG_VERSION = True

is_loaded = False

def try_load_or_compile():
    global is_loaded
    if is_loaded: return

    """直接绕过 JIT 检查，通过二进制 .pyd 文件加载底层 CUDA 算子"""
    try:
        # 获取 PyTorch extensions 的默认缓存目录
        from torch.utils import cpp_extension
        import importlib.util
        import sys
        build_dir = cpp_extension._get_build_directory(EXT_NAME, verbose=False)
        pyd_path = os.path.join(build_dir, f"{EXT_NAME}.pyd")
        
        if not os.path.exists(pyd_path):
            raise FileNotFoundError(f"在缓存目录中找不到对应的 .pyd 文件: {pyd_path}")
            
        spec = importlib.util.spec_from_file_location(EXT_NAME, pyd_path)
        assert spec is not None
        assert spec.loader is not None
        ext = importlib.util.module_from_spec(spec)
        sys.modules[EXT_NAME] = ext
        spec.loader.exec_module(ext)
        logging.info(f"[ComfyUI-IceQuantE] Load cuda ext from {pyd_path}")
        is_loaded = True
        return
    except Exception as e:
        logging.warning(f"[ComfyUI-IceQuantE] Failed to load {pyd_path} for reason {e}, go to compile mode. Please make sure you are in MSVC command prompt environment in Windows.")

    sources = [
        path.absolute().as_posix()
        for ext in ["**/*.cu", "**/*.cpp"]
        for path in (Path(__file__).parent / "csrc").glob(ext)
    ]

    if sys.platform == "win32":
        # MSVC (cl.exe) 参数
        cxx_compile_args = ["/std:c++20", "/EHsc", "/permissive-"]
        # nvcc 通过 -Xcompiler 把 MSVC 参数转发给主机编译器
        nvcc_compile_args = [
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "-Xcompiler", "/EHsc",
            "-Xcompiler", "/permissive-",
            "-gencode", "arch=compute_120f,code=sm_120", # for rtx 50 card
            '-Xcompiler=/Zc:preprocessor',
        ]
        if DEBUG_VERSION:
            cxx_compile_args.extend(["/Od", "/Zi"])
            nvcc_compile_args.extend(["-O0", "-g", "-G", "-DCUTLASS_DEBUG_TRACE_LEVEL=3", "-DCUTLASS_DEBUG_ENABLE=1"])
        else:
            cxx_compile_args.extend(["/O2"])
            nvcc_compile_args.extend(["-O3", "-DNDEBUG", "-Xcompiler", "/O2"])
    else:
        cxx_compile_args = ["-std=c++17"]
        nvcc_compile_args = [
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "-Xcompiler",
            "-funroll-loops",
            "-Xcompiler",
            "-finline-functions",
            "-gencode", "arch=compute_120f,code=sm_120",
        ]

        if self.DEBUG_VERSION:
            nvcc_compile_args.extend(
                [
                    "-O0",
                    "-DCUTLASS_DEBUG_TRACE_LEVEL=3",
                    "-DCUTLASS_DEBUG_ENABLE=1",
                    "-g",
                ],
            )
        else:
            cxx_compile_args.extend(["-O3"])
            nvcc_compile_args.extend(["-O3", "-DNDEBUG"])

    _ = load( # load to torch.ops
        name=EXT_NAME,
        sources=sources,
        extra_cflags=cxx_compile_args,
        extra_cuda_cflags=nvcc_compile_args,
        verbose=True,
    )
    is_loaded = True

def transpose_packed_nvfp4_with_2dscale(self, values: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    # FIXME this function currently support hi_first=False
    try_load_or_compile()
    return torch.ops.icequante.transpose_packed_nvfp4_with_2dscale(values, rows, cols)
