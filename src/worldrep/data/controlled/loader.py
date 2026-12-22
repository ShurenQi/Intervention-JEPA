"""Ordered batches for controlled images and relation calibration."""

from functools import partial
from itertools import islice
import os
import torch
from torch.utils.data import DataLoader, Dataset
from worldrep.data.controlled.dataset import collate_worlds


def configure_cpu_affinity(cfg):

    import os
    import ctypes
    import struct
    from ctypes import wintypes

    if (
        not cfg["train"].get("prefer_performance_cores", False)
        or os.name != "nt"
        or ctypes.sizeof(ctypes.c_void_p) != 8
    ):
        return None
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel.GetLogicalProcessorInformationEx
    query.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    length = wintypes.DWORD()
    query(0, None, ctypes.byref(length))
    if not 0 < length.value < 2**20:
        return None
    buffer = ctypes.create_string_buffer(length.value)
    if not query(0, buffer, ctypes.byref(length)):
        return None
    offset, cores = 0, []
    while offset < length.value:
        relationship, size = struct.unpack_from("II", buffer.raw, offset)
        if relationship != 0 or size < 48 or offset + size > length.value:
            return None
        groups = struct.unpack_from("H", buffer.raw, offset + 30)[0]
        mask, group = struct.unpack_from("QH", buffer.raw, offset + 32)
        if groups != 1 or group != 0:
            return None
        cores.append((buffer.raw[offset + 9], mask))
        offset += size
    if not cores or len({c for c, _ in cores}) == 1:
        return None
    fastest = max(c for c, _ in cores)
    selected = 0
    for efficiency, mask in cores:
        if efficiency == fastest:
            selected |= mask
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    process = kernel.GetCurrentProcess()
    kernel.GetProcessAffinityMask.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    current, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(
        process, ctypes.byref(current), ctypes.byref(system)
    ):
        return None
    selected &= current.value
    if selected.bit_count() < 4:
        return None
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    return selected if kernel.SetProcessAffinityMask(process, selected) else None


def initialize_worker(worker_id, threads):

    torch.set_num_threads(threads)


def data_worker_count(configured):

    if (
        isinstance(configured, bool)
        or not isinstance(configured, int)
        or configured < 0
    ):
        raise ValueError("Invalid configured data worker count")
    value = os.environ.get("WORLDREP_DATA_WORKERS")
    if value is None:
        return configured
    if not value.isascii() or not value.isdecimal() or int(value) < 1:
        raise ValueError("WORLDREP_DATA_WORKERS must be a positive integer")
    return min(configured, int(value))


def loader_options(cfg, device, *, workers=None):
    if workers is None:
        workers = cfg["train"].get("workers", 0)
    workers = data_worker_count(workers)
    threads = cfg["train"].get("worker_threads", 4)
    if (
        not isinstance(workers, int)
        or workers < 0
        or not isinstance(threads, int)
        or threads < 1
    ):
        raise ValueError("Invalid loader worker/thread count")
    options = dict(
        num_workers=workers,
        collate_fn=collate_worlds,
        pin_memory=bool(
            cfg["train"].get("pin_memory", False) and device.type == "cuda"
        ),
        generator=torch.Generator().manual_seed(cfg["seed"] + 705),
    )
    if workers:
        import multiprocessing
        import os
        import sys
        from pathlib import Path

        if os.name == "nt":
            hidden_python = Path(sys.executable).with_name("pythonw.exe")
            if not hidden_python.is_file():
                raise ValueError(
                    "Hidden Windows workers require pythonw.exe in the current environment"
                )
            multiprocessing.set_executable(str(hidden_python))
        options.update(
            worker_init_fn=partial(initialize_worker, threads=threads),
            prefetch_factor=cfg["train"].get("prefetch_factor", 2),
            persistent_workers=True,
            multiprocessing_context="spawn",
        )
    return options


class SkippingBatches:
    def __init__(self, batches, start):
        self.batches = batches
        self.start = start

    def __iter__(self):
        return islice(iter(self.batches), self.start, None)

    def __len__(self):
        return max(0, len(self.batches) - self.start)


class LimitedBatches:
    """A fixed prefix of a batch sampler."""

    def __init__(self, batches, count):
        if not isinstance(count, int) or count < 1:
            raise ValueError("Positive bounded batch count required")
        self.batches, self.count = batches, count

    def __iter__(self):
        return islice(iter(self.batches), self.count)

    def __len__(self):
        return min(len(self.batches), self.count)


def close_iterator(iterator):
    if hasattr(iterator, "_shutdown_workers"):
        iterator._shutdown_workers()


class CalibrationDataset(Dataset):
    def __init__(self, dataset, indices, *, cache=False):
        self.dataset = dataset
        self.indices = indices
        self.cache = {} if cache else None

    def __len__(self):
        return len(self.indices) * len(self.dataset.protocol.primitives)

    def __getitem__(self, i):
        if self.cache is not None and i in self.cache:
            return self.cache[i]
        g, index = divmod(i, len(self.indices))
        sample = self.dataset.make(
            self.indices[index], self.dataset.protocol.primitives(g)
        )
        if self.cache is not None:
            self.cache[i] = sample
        return sample


def calibration_loader(dataset, cfg, device, *, rank=0, world_size=1, cache=False):
    if dataset.split != "train":
        raise ValueError("Calibration must use train originals")
    selected = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(cfg["seed"] + 704)
    )[: cfg["train"]["calibration_originals"]].tolist()
    if world_size > 1:
        from worldrep.common.partition import partition

        selected = selected[partition(len(selected), rank, world_size)]
    n = len(selected)
    size = cfg["train"]["batch_size"]
    if not n:
        raise ValueError("Calibration originals unavailable")

    chunks = [
        list(range(g * n + start, g * n + min(start + size, n)))
        for g in dataset.protocol.primitives
        for start in range(0, n, size)
    ]
    return DataLoader(
        CalibrationDataset(dataset, selected, cache=cache),
        batch_sampler=chunks,
        **loader_options(cfg, device, workers=cfg["train"].get("auxiliary_workers")),
    )


class RepeatedCalibration:
    """Calibration batches for the current dataset epoch."""

    def __init__(self, dataset, cfg, device, *, rank=0, world_size=1):
        self.dataset, self.cfg, self.device = dataset, cfg, device
        self.rank, self.world_size = rank, world_size
        self.epoch = dataset.epoch
        self.loader = None

    def __iter__(self):
        if self.dataset.epoch != self.epoch:
            raise ValueError("Close the relation cache before changing its world epoch")
        if self.loader is None:
            self.loader = calibration_loader(
                self.dataset,
                self.cfg,
                self.device,
                rank=self.rank,
                world_size=self.world_size,
                cache=True,
            )
        return iter(self.loader)

    def close(self):
        if self.loader is not None:
            iterator = getattr(self.loader, "_iterator", None)
            if iterator is not None:
                close_iterator(iterator)
            self.loader = None


_WORKER_JOB_HANDLE = None


def contain_worker_processes():

    import os

    global _WORKER_JOB_HANDLE
    if os.name != "nt":
        return False
    if _WORKER_JOB_HANDLE is not None:
        return True
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimits),
            ("IoInfo", ctypes.c_ulonglong * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = 0x2000
    if not kernel.SetInformationJobObject(
        job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
    ):
        error = ctypes.get_last_error()
        kernel.CloseHandle(job)
        raise ctypes.WinError(error)
    if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
        error = ctypes.get_last_error()
        kernel.CloseHandle(job)
        raise ctypes.WinError(error)
    _WORKER_JOB_HANDLE = job
    return True
