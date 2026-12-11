"""Monitor an isolated benchmark subprocess and its GPU PID(s) at 5 Hz."""

import csv
import ctypes as c
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

tag = str(Path(sys.argv[1]).absolute())
lib = c.CDLL("libnvidia-ml.so.1")
assert lib.nvmlInit_v2() == 0
gpu = c.c_void_p()
if "PEEL_GPU_UUID" in os.environ:
    assert lib.nvmlDeviceGetHandleByUUID(os.environ["PEEL_GPU_UUID"].encode(), c.byref(gpu)) == 0
else:
    assert lib.nvmlDeviceGetHandleByIndex_v2(0, c.byref(gpu)) == 0


class Proc(c.Structure):
    _fields_ = [("pid", c.c_uint), ("used", c.c_ulonglong), ("gi", c.c_uint), ("ci", c.c_uint)]


class Util(c.Structure):
    _fields_ = [("gpu", c.c_uint), ("mem", c.c_uint)]


def sample(ids):
    count = c.c_uint(128)
    pp = (Proc * 128)()
    code = lib.nvmlDeviceGetComputeRunningProcesses_v2(gpu, c.byref(count), pp)
    ours = None if code else sum(p.used for p in pp[: count.value] if p.pid in ids) / 2**20
    other = [p.pid for p in pp[: count.value] if p.pid not in ids]
    use = Util()
    power = c.c_uint()
    utilization = use.gpu if lib.nvmlDeviceGetUtilizationRates(gpu, c.byref(use)) == 0 else None
    watts = power.value / 1000 if lib.nvmlDeviceGetPowerUsage(gpu, c.byref(power)) == 0 else None
    return ours, utilization, watts, None if code else len(other)


start = time.monotonic()
with Path(tag + ".log").open("w") as log, Path(tag + "-resources.csv").open("w") as csvfile:
    child = subprocess.Popen(sys.argv[2:], stdout=log, stderr=subprocess.STDOUT)
    proc = psutil.Process(child.pid)
    w = csv.writer(csvfile)
    w.writerow(
        [
            "wall_s",
            "pid_vram_MiB",
            "device_util_pct",
            "device_power_W",
            "max_process_rss_MiB",
            "other_compute_pids",
        ]
    )
    while child.poll() is None:
        try:
            ps = [proc] + proc.children(recursive=True)
        except psutil.Error:
            ps = []
        memory = []
        for p in ps:
            try:
                memory.append(p.memory_info().rss)
            except psutil.Error:
                pass
        v, u, power, o = sample({p.pid for p in ps})
        w.writerow([time.monotonic() - start, v, u, power, max(memory or [0]) / 2**20, o])
        csvfile.flush()
        time.sleep(0.2)
print(tag, child.returncode, time.monotonic() - start, flush=True)
Path(tag + "-process.json").write_text(
    json.dumps(dict(exit_code=child.returncode, wall_s=time.monotonic() - start))
)
sys.exit(child.returncode)
