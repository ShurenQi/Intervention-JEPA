"""Numerical settings and file bindings."""

import os
from pathlib import Path
from worldrep.common.io import sha256


def offline_mode():
    return any(
        os.environ.get(key, "").lower() in ("1", "true", "yes")
        for key in ("WORLDREP_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def numeric_environment():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["MKL_CBWR"] = "AVX2,STRICT"
    os.environ["ATEN_CPU_CAPABILITY"] = "avx2"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"


def binding(path, **extra):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha256(path), **extra)
