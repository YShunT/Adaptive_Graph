"""GPU memory management for a shared GPU: cap the usage and return free memory promptly.

Usage in a run script:

* ``setup(device, limit_gb)``: once at the start of ``main``. Checks that the
  GPU exists and is idle, and caps the memory this process may allocate.
* ``release(device)``: after each training run and at the end of each year,
  not at every step.
* ``peak(device)``: log it at the end.

None of these change the computed results, and all are no-ops on the CPU.
"""

from __future__ import annotations

import subprocess

import torch

DEFAULT_LIMIT_GB = 2.0
SHARED_MARGIN_GB = 4.0  # when sharing, memory left free beyond our own cap for other users
GB = 1024**3


def setup(device: torch.device, limit_gb: float, allow_shared: bool = False) -> None:
    """Refuse to start on a busy GPU and cap the memory this process can allocate.

    When the cap is reached, PyTorch first returns its cached blocks and
    retries, and raises an out-of-memory error only if that is not enough.

    Args:
        device: Device of the run. Nothing happens unless it is a CUDA device.
        limit_gb: Memory cap in GB.
        allow_shared: Start even if other processes use the GPU, as long as at
            least ``limit_gb + SHARED_MARGIN_GB`` is free. Use only with the
            permission of the GPU's other users.

    Raises:
        SystemExit: If the GPU does not exist, is busy, or lacks free memory.
    """
    if device.type != "cuda":
        return
    index = device.index or 0
    if index >= torch.cuda.device_count():
        raise SystemExit(f"--device {device} が指定されたが、その GPU は使えない")
    query = [
        "nvidia-smi",
        f"--id={index}",
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader",
    ]
    users = subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip()
    listed = "; ".join(users.splitlines())
    if users and not allow_shared:
        raise SystemExit(f"GPU {index} はほかのプロセスが使っているので始めない：{listed}")
    if users:
        free = torch.cuda.mem_get_info(index)[0] / GB
        if free < limit_gb + SHARED_MARGIN_GB:
            raise SystemExit(
                f"GPU {index} の空きが {free:.1f} GB で、"
                f"上限 {limit_gb} GB ＋余裕 {SHARED_MARGIN_GB} GB に足りないので始めない"
            )
        print(
            f"GPU {index} をほかのプロセスと共有して使う"
            f"（空き {free:.1f} GB、上限 {limit_gb} GB）：{listed}",
            flush=True,
        )
    total = torch.cuda.get_device_properties(index).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit_gb * GB / total), index)


def release(device: torch.device) -> None:
    """Return the memory PyTorch keeps cached for reuse to the GPU."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def peak(device: torch.device) -> str:
    """Describe this process's peak memory.

    *Used* is the memory the computation needed; *reserved* also includes
    PyTorch's cache.
    """
    if device.type != "cuda":
        return "GPU は使っていない"
    used = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    return f"GPUメモリの最大：使用 {used / GB:.2f} GB、確保 {reserved / GB:.2f} GB"
