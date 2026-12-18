"""Windows: ends the model server together with the app, even if the app is killed and can't do it itself."""

import ctypes
import sys
from typing import Any

KILL_ON_JOB_CLOSE = 0x2000
EXTENDED_LIMITS = 9  # JobObjectExtendedLimitInformation
SET_QUOTA_AND_TERMINATE = 0x0101

_job: Any = None  # never closed: Windows does that when this process ends, which ends the job's processes


class _Limits(ctypes.Structure):
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION"""

    _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", ctypes.c_uint32),
                ("min_working_set", ctypes.c_size_t), ("max_working_set", ctypes.c_size_t), ("active_processes", ctypes.c_uint32),
                ("affinity", ctypes.c_size_t), ("priority", ctypes.c_uint32), ("scheduling", ctypes.c_uint32),
                ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]


def end_with_this_process(pid: int) -> None:
    """Does nothing on other systems, or if Windows refuses: stopping the app normally still stops the server."""
    global _job
    if sys.platform != "win32":
        return
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    for name in ("CreateJobObjectW", "OpenProcess"):
        getattr(k32, name).restype = ctypes.c_void_p
    if _job is None:
        job = ctypes.c_void_p(k32.CreateJobObjectW(None, None))
        limits = _Limits(flags=KILL_ON_JOB_CLOSE)
        if not job or not k32.SetInformationJobObject(job, EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)):
            return
        _job = job
    process = ctypes.c_void_p(k32.OpenProcess(SET_QUOTA_AND_TERMINATE, False, pid))
    if process:
        k32.AssignProcessToJobObject(_job, process)
        k32.CloseHandle(process)
