from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SOURCE = _HERE / "_kernel.c"


_LIBNAME = "_kernel_lib.dll" if sys.platform == "win32" else "_kernel_lib.so"
_TARGET = _HERE / _LIBNAME

_int_p = ctypes.POINTER(ctypes.c_int)
_double_p = ctypes.POINTER(ctypes.c_double)


class Context(ctypes.Structure):
    _fields_ = [
        ("n_ops", ctypes.c_int),
        ("n_machines", ctypes.c_int),
        ("n_tools", ctypes.c_int),
        ("n_active", ctypes.c_int),
        ("machine_of", _int_p),
        ("tool_of", _int_p),
        ("job_prev", _int_p),
        ("active", _int_p),
        ("dur", _double_p),
        ("m_flat", _int_p),
        ("m_off", _int_p),
        ("t_flat", _int_p),
        ("t_off", _int_p),
        ("loading", _double_p),
        ("unloading", _double_p),
        ("travel", _double_p),
    ]


_library = None
_load_attempted = False
_cache: dict[int, tuple] = {}


def _int_array(values) -> ctypes.Array:
    return (ctypes.c_int * len(values))(*values)


def _double_array(values) -> ctypes.Array:
    return (ctypes.c_double * len(values))(*values)


def _compile() -> Path | None:
    if not _SOURCE.is_file():
        return None
    for compiler in ("cc", "gcc", "clang"):
        if not _which(compiler):
            continue
        flags = ["-O2", "-shared", "-fPIC"] if sys.platform != "win32" else ["-O2", "-shared"]
        try:
            result = subprocess.run([compiler, *flags, "-o", str(_TARGET), str(_SOURCE)],
                                    capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0 and _TARGET.is_file():
            return _TARGET
    return None


def _which(name: str) -> str | None:
    from shutil import which
    return which(name)


def load():
    global _library, _load_attempted
    if _library is not None or _load_attempted:
        return _library
    _load_attempted = True
    if os.environ.get("EMA_NO_KERNEL"):
        return None
    target = _TARGET if _TARGET.is_file() else _compile()
    if target is None:
        return None
    try:
        library = ctypes.CDLL(str(target))
    except OSError:
        return None
    library.schedule_score.restype = ctypes.c_int
    library.schedule_score.argtypes = [ctypes.POINTER(Context), ctypes.c_int, ctypes.c_int,
                                       ctypes.c_int, ctypes.c_int, ctypes.c_int, _double_p]
    _library = library
    return _library


class Kernel:

    def __init__(self, instance):
        self.library = load()
        self.instance = instance
        self.context = Context()
        self.context.n_ops = instance.operations
        self.context.n_machines = instance.machines
        self.context.n_tools = instance.tools
        self.context.n_active = 0
        self._out = (ctypes.c_double * 3)()
        machines, tools = instance.machines, instance.tools
        job_prev = []
        for op in range(instance.operations):
            job, step = instance.job_step(op)
            job_prev.append(instance.op_id(job, step - 1) if step > 0 else -1)
        self._job_prev = _int_array(job_prev)
        self._loading = _double_array([instance.loading[m][t] for m in range(machines)
                                       for t in range(tools)])
        self._unloading = _double_array([instance.unloading[m][t] for m in range(machines)
                                         for t in range(tools)])
        self._travel = _double_array([instance.travel[i][j] for i in range(machines + 1)
                                      for j in range(machines + 1)])
        self.context.job_prev = self._job_prev
        self.context.loading = self._loading
        self.context.unloading = self._unloading
        self.context.travel = self._travel
        self._machine_of = None
        self._tool_of = None
        self._dur = None
        self._active = None
        self._m_flat = None
        self._m_off = None
        self._t_flat = None
        self._t_off = None

    def prepare(self, durations, machine_of, tool_of) -> None:
        self._dur = _double_array(durations)
        self._machine_of = _int_array(machine_of)
        self._tool_of = _int_array(tool_of)
        self.context.dur = self._dur
        self.context.machine_of = self._machine_of
        self.context.tool_of = self._tool_of

    def set_orders(self, machine_orders, tool_orders, active_ops) -> None:
        m_flat, m_off = [], [0]
        for order in machine_orders:
            m_flat.extend(order)
            m_off.append(len(m_flat))
        t_flat, t_off = [], [0]
        for order in tool_orders:
            t_flat.extend(order)
            t_off.append(len(t_flat))
        self._m_flat = _int_array(m_flat)
        self._m_off = _int_array(m_off)
        self._t_flat = _int_array(t_flat)
        self._t_off = _int_array(t_off)
        self._active = _int_array(active_ops)
        self.context.m_flat = self._m_flat
        self.context.m_off = self._m_off
        self.context.t_flat = self._t_flat
        self.context.t_off = self._t_off
        self.context.active = self._active
        self.context.n_active = len(active_ops)

    def score(self, op: int, machine: int, machine_pos: int, tool: int, tool_pos: int):
        status = self.library.schedule_score(ctypes.byref(self.context), op, machine, machine_pos,
                                             tool, tool_pos, self._out)
        if status != 1:
            return None
        return (self._out[0], self._out[1], self._out[2])


def for_instance(instance):
    key = id(instance)
    cached = _cache.get(key)
    if cached is not None and cached[0] is instance:
        return cached[1]
    if load() is None:
        return None
    kernel = Kernel(instance)
    _cache[key] = (instance, kernel)
    return kernel
