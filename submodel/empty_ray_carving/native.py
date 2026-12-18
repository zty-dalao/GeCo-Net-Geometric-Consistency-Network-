"""Compile the CPU traversal once per source revision in a local cache."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np


def load_dda():
    src = Path(__file__).with_name("dda.cpp").resolve()
    cache = src.parent / "__pycache__" / hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache / ("dda.dll" if os.name == "nt" else "dda.so")
    if not lib.exists():
        if os.name == "nt":
            command = 'cl /nologo /O2 /EHsc /openmp /LD /std:c++17 "{}" /Fe:dda.dll'.format(src)
            if not shutil.which("cl") or os.environ.get("VSCMD_ARG_TGT_ARCH") != "x64":
                finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
                root = subprocess.check_output([str(finder), "-latest", "-products", "*",
                                                "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                                "-property", "installationPath"], text=True).strip()
                command = f'call "{root}\\VC\\Auxiliary\\Build\\vcvars64.bat" && {command}'
            subprocess.run(command, cwd=cache, shell=True, check=True)
        else:
            subprocess.run(["g++", "-shared", "-fPIC", "-std=c++17", "-O3", "-fopenmp",
                            str(src), "-o", str(lib)], check=True)
    dll = ct.CDLL(str(lib))
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    common = [ct.c_int, f64, f64, ct.c_int, f64, f32, f32]
    dll.carve.argtypes = common + [f64]
    dll.depth.argtypes = common + [ct.c_int, f32, f64]
    dll.carve.restype = dll.depth.restype = None
    return dll
