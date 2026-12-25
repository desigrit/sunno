"""Sample whole-board NVML counters separately from caption timestamps."""
import math
import os
import statistics
import threading
import time


def summarize(samples):
    if not samples:
        return {}
    power = [v[1] for v in samples]
    elapsed = samples[-1][0] - samples[0][0]
    joules = sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(samples, samples[1:]))
    return dict(samples=len(power), seconds=round(elapsed,2),
                mean_watts=round(joules/elapsed if elapsed else power[0],2),
                peak_watts=round(max(power),2), watt_hours=round(joules/3600,4),
                mean_gpu_percent=round(statistics.mean(v[2] for v in samples),1),
                peak_device_mib=max(v[3] for v in samples), peak_temperature=max(v[4] for v in samples))


class Meter:
    def __init__(self):
        self.stop = threading.Event()
        self.rows = []
        self.metadata = {}
        self.thread = None
        try:
            import pynvml as nv
            nv.nvmlInit()
            self.nv = nv
            self.handle = h = nv.nvmlDeviceGetHandleByIndex(0)
            self.metadata = dict(name=nv.nvmlDeviceGetName(h), driver=nv.nvmlSystemGetDriverVersion(),
                                 device_mib=nv.nvmlDeviceGetMemoryInfo(h).total//2**20,
                                 power_limit_w=nv.nvmlDeviceGetPowerManagementLimit(h)/1000)
        except Exception:
            return
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def _sample(self):
        nv, h = self.nv, self.handle
        while not self.stop.is_set():
            try:
                self.rows.append((time.monotonic(), nv.nvmlDeviceGetPowerUsage(h)/1000,
                                  nv.nvmlDeviceGetUtilizationRates(h).gpu,
                                  nv.nvmlDeviceGetMemoryInfo(h).used//2**20,
                                  nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)))
            except Exception:
                break
            self.stop.wait(.25)

    def finish(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2)
        import psutil
        mem = psutil.Process().memory_info()
        return dict(peak_mib=getattr(mem, "peak_wset", mem.rss)//2**20,
                    gpu=dict(**self.metadata, **summarize(self.rows)))
