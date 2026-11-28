"""Request Windows idle-sleep prevention while project training uses AC power."""

import argparse
import ctypes
import json
import os
from ctypes import wintypes
from pathlib import Path

from project_status import queue_active
from tfbi_hqml.research_io import exclusive_lock


OUTPUT = Path(__file__).resolve().parents[1] / "data/extensions"
SYNCHRONIZE = 0x00100000
WAIT_TIMEOUT = 0x00000102
WAIT_OBJECT_0 = 0
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


class SystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ac_line_status", ctypes.c_ubyte),
        ("battery_flag", ctypes.c_ubyte),
        ("battery_life_percent", ctypes.c_ubyte),
        ("system_status_flag", ctypes.c_ubyte),
        ("battery_life_time", wintypes.DWORD),
        ("battery_full_life_time", wintypes.DWORD),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuation", action="store_true",
                        help="Follow the full core and supplementary continuation")
    args = parser.parse_args()
    if os.name != "nt":
        raise SystemExit("This idle-sleep request is available on Windows only.")
    if args.continuation:
        keeper_lock = "continuation_awake.lock"
        runner_lock = "remaining_work.lock"
        state_file = "remaining_work_status.json"
        pid_key = "pid"
    else:
        keeper_lock = "training_awake.lock"
        runner_lock = "training_queue.lock"
        state_file = "queue_status.json"
        pid_key = "runner_pid"
    with exclusive_lock(OUTPUT / keeper_lock):
        if not queue_active(OUTPUT, runner_lock):
            raise SystemExit("There is no live runner to keep awake.")
        state = json.loads((OUTPUT / state_file).read_text(encoding="utf-8"))
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        kernel.GetSystemPowerStatus.argtypes = [ctypes.POINTER(SystemPowerStatus)]
        kernel.GetSystemPowerStatus.restype = wintypes.BOOL
        kernel.SetThreadExecutionState.argtypes = [wintypes.DWORD]
        kernel.SetThreadExecutionState.restype = wintypes.DWORD

        process = kernel.OpenProcess(SYNCHRONIZE, False, state[pid_key])
        if not process:
            raise ctypes.WinError(ctypes.get_last_error())
        held = False
        try:
            while True:
                outcome = kernel.WaitForSingleObject(process, 0)
                if outcome == WAIT_OBJECT_0:
                    break
                if outcome != WAIT_TIMEOUT:
                    raise ctypes.WinError(ctypes.get_last_error())
                power = SystemPowerStatus()
                on_ac = bool(kernel.GetSystemPowerStatus(ctypes.byref(power))) and power.ac_line_status == 1
                if on_ac != held:
                    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on_ac else 0)
                    if not kernel.SetThreadExecutionState(flags):
                        raise OSError("Windows rejected the idle-sleep request.")
                    held = on_ac
                    print("Idle-sleep request active on AC power." if held else "Idle-sleep request released.", flush=True)
                outcome = kernel.WaitForSingleObject(process, 10_000)
                if outcome == WAIT_OBJECT_0:
                    break
                if outcome != WAIT_TIMEOUT:
                    raise ctypes.WinError(ctypes.get_last_error())
        finally:
            if held:
                kernel.SetThreadExecutionState(ES_CONTINUOUS)
            kernel.CloseHandle(process)
        print("Training runner exited. Idle-sleep request released.", flush=True)


if __name__ == "__main__":
    main()
