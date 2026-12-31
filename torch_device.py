"""Detect the local GPU and keep a matching PyTorch build installed.

Herbivora uses CUDA on NVIDIA Windows/Linux, Metal (MPS) on Apple GPUs, and
CPU otherwise. The public PyTorch CUDA 12.4 wheels are too old for the
torchvision builds pulled by requirements.txt, so a later ``pip install -r
requirements.txt`` can replace a CUDA wheel with the CPU package from PyPI.
This module chooses a CUDA index that matches the current driver and restores
the GPU wheels after the rest of the dependencies are installed.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

LogFn = Callable[[str], None]

# torchvision on PyPI currently requires torch>=2.14. CUDA indexes older than
# 12.6 do not publish those wheels, so they cannot survive requirements.txt.
_CUDA_INDEXES: tuple[tuple[tuple[int, int], str], ...] = (
    ((13, 2), "cu132"),
    ((13, 0), "cu130"),
    ((12, 6), "cu126"),
)
_PYTORCH_INDEX = "https://download.pytorch.org/whl/{tag}"
_PYPI_INDEX = "https://pypi.org/simple"


def _log(log: LogFn | None, message: str) -> None:
    if log is not None:
        log(message)
    else:
        print(message, flush=True)


def nvidia_smi_output() -> str | None:
    """Return ``nvidia-smi`` stdout when an NVIDIA driver responds."""
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout or ""


def nvidia_gpu_present() -> bool:
    return nvidia_smi_output() is not None


def driver_cuda_version() -> tuple[int, int] | None:
    """CUDA version reported by the installed NVIDIA driver, if any."""
    output = nvidia_smi_output()
    if not output:
        return None
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", output)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def cuda_index_tag() -> str | None:
    """Return the newest CUDA wheel tag supported by this NVIDIA driver."""
    version = driver_cuda_version()
    if version is None:
        return None
    for minimum, tag in _CUDA_INDEXES:
        if version >= minimum:
            return tag
    return None


def cuda_index_url() -> str | None:
    tag = cuda_index_tag()
    if tag is None:
        return None
    return _PYTORCH_INDEX.format(tag=tag)


def preferred_torch_device_name() -> str:
    """Return ``cuda``, ``mps``, or ``cpu`` for the current interpreter."""
    try:
        import torch
    except ImportError:
        if nvidia_gpu_present():
            return "cuda"
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def describe_runtime_device() -> str:
    """Human-readable device line for the GUI log."""
    try:
        import torch
    except ImportError:
        return "PyTorch is not installed."
    name = preferred_torch_device_name()
    if name == "cuda":
        gpu = torch.cuda.get_device_name(0)
        return f"Using GPU: {gpu} (CUDA {torch.version.cuda}, torch {torch.__version__})"
    if name == "mps":
        return f"Using Apple GPU (Metal/MPS, torch {torch.__version__})"
    if nvidia_gpu_present():
        return (
            f"NVIDIA GPU detected, but PyTorch is CPU-only ({torch.__version__}). "
            "Herbivora will try to install the CUDA build."
        )
    return f"Using CPU (torch {torch.__version__})"


def torch_build_matches_hardware() -> bool:
    """True when the installed torch can use the GPU that this machine has."""
    try:
        import torch
    except ImportError:
        return False
    if nvidia_gpu_present() and cuda_index_tag() is not None:
        return bool(torch.cuda.is_available())
    if platform.system() == "Darwin":
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and hasattr(mps, "is_available"):
            return True
    return True


def _pip_install_torch(
    py: Path,
    *,
    index_url: str | None,
    log: LogFn | None,
    force: bool,
) -> None:
    cmd = [
        str(py),
        "-m",
        "pip",
        "install",
        "--retries",
        "10",
        "--timeout",
        "30",
        "--upgrade",
    ]
    if force:
        cmd.append("--force-reinstall")
    cmd.extend(["torch", "torchvision"])
    if index_url:
        cmd.extend(["--index-url", index_url, "--extra-index-url", _PYPI_INDEX])
    _log(log, "$ " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        _log(log, line.rstrip("\n"))
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"PyTorch install failed with exit code {code}")


def install_torch_for_flavor(
    py: Path,
    flavor: str,
    log: LogFn | None = None,
    *,
    force: bool = False,
) -> str:
    """Install torch/torchvision for ``cpu``, ``cuda``, or ``macos``.

    Returns the flavor that was actually installed.
    """
    if flavor == "macos" or (flavor == "auto" and platform.system() == "Darwin"):
        _log(log, "Installing native PyTorch for macOS (Metal/MPS included) …")
        _pip_install_torch(py, index_url=None, log=log, force=force)
        return "macos"

    want_cuda = flavor == "cuda" or (flavor == "auto" and nvidia_gpu_present())
    if want_cuda:
        index = cuda_index_url()
        tag = cuda_index_tag()
        driver = driver_cuda_version()
        if index is None or tag is None:
            _log(
                log,
                "NVIDIA GPU detected, but the driver CUDA version is older than 12.6. "
                "Installing CPU wheels. Update the NVIDIA driver to enable GPU inference.",
            )
            _pip_install_torch(
                py,
                index_url=_PYTORCH_INDEX.format(tag="cpu"),
                log=log,
                force=force,
            )
            return "cpu"
        driver_txt = f"{driver[0]}.{driver[1]}" if driver else "unknown"
        _log(
            log,
            f"NVIDIA GPU detected (driver CUDA {driver_txt}) — installing {tag} wheels",
        )
        _pip_install_torch(py, index_url=index, log=log, force=force)
        return "cuda"

    _log(log, "No NVIDIA GPU detected — installing CPU wheels")
    _pip_install_torch(
        py,
        index_url=_PYTORCH_INDEX.format(tag="cpu"),
        log=log,
        force=force,
    )
    return "cpu"


def restore_torch_after_requirements(
    py: Path,
    flavor: str,
    log: LogFn | None = None,
) -> str:
    """Reinstall the matching torch wheels after requirements.txt.

    ``pip install -r requirements.txt`` can replace a CUDA build with the CPU
    package from PyPI because torchvision currently depends on a newer torch
    than the old CUDA 12.4 index provides.
    """
    _log(log, "Restoring the PyTorch build that matches this computer …")
    return install_torch_for_flavor(py, flavor, log, force=True)


def ensure_torch_matches_hardware(log: LogFn | None = None) -> bool:
    """Install CUDA/MPS wheels when the current environment cannot use the GPU.

    Returns True when a reinstall ran and the process should restart.
    """
    if os.environ.get("HERBIVORA_TORCH", "").strip().lower() == "cpu":
        return False
    if torch_build_matches_hardware():
        return False
    if not nvidia_gpu_present():
        return False
    _log(log, "NVIDIA GPU found, but this environment has CPU-only PyTorch.")
    _log(log, "Installing the CUDA build so Herbivora can use the GPU automatically …")
    install_torch_for_flavor(Path(sys.executable), "cuda", log, force=True)
    return True


def restart_current_process() -> None:
    """Replace this process so a newly installed torch build is imported."""
    os.execv(sys.executable, [sys.executable, *sys.argv])


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Install or repair Herbivora PyTorch")
    parser.add_argument(
        "--flavor",
        choices=("auto", "cpu", "cuda", "macos"),
        default="auto",
        help="PyTorch build to install (default: auto-detect GPU)",
    )
    parser.add_argument(
        "--ensure",
        action="store_true",
        help="Repair the current interpreter when an NVIDIA GPU is present but CUDA torch is missing",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force-reinstall torch and torchvision",
    )
    args = parser.parse_args(argv)
    try:
        if args.ensure:
            changed = ensure_torch_matches_hardware()
            print("repaired" if changed else "ok")
            return 0
        flavor = args.flavor
        if flavor == "auto" and platform.system() == "Darwin":
            flavor = "macos"
        install_torch_for_flavor(Path(sys.executable), flavor, force=args.force)
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
