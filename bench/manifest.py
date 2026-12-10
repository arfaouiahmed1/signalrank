"""Record what a run used: versions, hardware class, seed. No hostnames or user names."""
import importlib.metadata as md
import os
import platform
import subprocess
import sys

PACKAGES = ["torch", "sentence-transformers", "transformers", "numpy", "rank-bm25", "huggingface-hub"]


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _gpu_name(device: str):
    if not device.startswith("cuda"):
        return None
    import torch
    return torch.cuda.get_device_name(0)


def _ram_gb() -> float:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError):
        return 0.0


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def collect(seed: int, extra: dict | None = None, device: str = "cpu") -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
    return {
        "python": sys.version.split()[0],
        "packages": versions,
        "hardware": {"cpu": _cpu_model(), "logical_cores": os.cpu_count(), "ram_gb": _ram_gb(), "device": device, "gpu": _gpu_name(device)},
        "seed": seed,
        "git_commit": _git_commit(),
        **(extra or {}),
    }
