"""Verify Wave 40 stored PTX on sm_120 with guards and an unfused negative control."""
from __future__ import annotations

from array import array
from contextlib import ExitStack
import ctypes as c
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
PTXAS_SHA = '7f6f04d25e5a7ab2c07c15e4ef26a07cec08104ebfebf364331fafa8f3c443d6'
PAD, THREADS = 256, 256
CANARY = -62037.25


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


# Use the system driver directly. No runtime or Python module from either ZIP is loaded.
I, U, P, D, SIZE = c.c_int, c.c_uint, c.c_void_p, c.c_uint64, c.c_size_t


def driver():
    cuda = c.WinDLL('nvcuda.dll', winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    def invoke(name, *args):
        fn = getattr(cuda, name)
        fn.restype = I
        fn.argtypes = [kind for kind, _ in args]
        code = fn(*(value for _, value in args))
        if code:
            raise RuntimeError(f'{name} returned CUDA driver error {code}')
    return invoke


def out(obj):
    return c.POINTER(type(obj)), c.byref(obj)


