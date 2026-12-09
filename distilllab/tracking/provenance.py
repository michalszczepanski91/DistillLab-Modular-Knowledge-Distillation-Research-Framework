"""Environment, hardware and repository provenance (never raises)."""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def _run(cmd: list[str], cwd: str | None = None, timeout: float = 10.0) -> str | None:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except Exception:
        return None


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def git_info(root: Path | None = None) -> dict[str, Any]:
    root = str(root or repo_root())
    commit = _run(["git", "rev-parse", "HEAD"], root)
    status = _run(["git", "status", "--porcelain"], root)
    return {
        "commit": commit.strip() if commit else None,
        "branch": (_run(["git", "rev-parse", "--abbrev-ref", "HEAD"], root) or "").strip() or None,
        "dirty": bool(status.strip()) if status is not None else None,
        "status_porcelain": status,
    }


def git_diff(root: Path | None = None) -> str:
    return _run(["git", "diff", "HEAD"], str(root or repo_root()), timeout=30) or ""


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch

        info.update(torch=torch.__version__, cuda_runtime=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None)
    except Exception:
        pass
    for mod in ("timm", "torchvision", "numpy", "yaml"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    info["in_docker"] = os.environ.get("DISTILLLAB_IN_DOCKER") == "1"
    info["docker_image"] = os.environ.get("DISTILLLAB_IMAGE")
    info["docker_profile"] = os.environ.get("DISTILLLAB_PROFILE")
    info["host"] = os.environ.get("DISTILLLAB_HOST")
    return info


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {"machine": platform.machine(), "cpu_count": os.cpu_count()}
    try:
        mem = Path("/proc/meminfo").read_text().splitlines()[0]
        info["system_memory_kb"] = int(mem.split()[1])
    except Exception:
        pass
    for f in ("/etc/nv_tegra_release", "/proc/device-tree/model"):
        try:
            info[Path(f).name] = Path(f).read_text().strip("\x00\n ").splitlines()[0]
        except Exception:
            pass
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = {"name": p.name, "capability": f"{p.major}.{p.minor}",
                           "total_memory_mb": p.total_memory // 2**20,
                           "multiprocessors": p.multi_processor_count}
            smi = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
            if smi:
                info["driver"] = smi.strip()
    except Exception:
        pass
    return info


def pip_freeze() -> str:
    return _run([sys.executable, "-m", "pip", "freeze"], timeout=60) or ""


SNAPSHOT_DIRS = ("distilllab", "configs", "scripts", "docker", "tests")
SNAPSHOT_FILES = ("pyproject.toml",)


def source_files(root: Path | None = None) -> list[Path]:
    root = root or repo_root()
    files = [root / f for f in SNAPSHOT_FILES if (root / f).is_file()]
    for d in SNAPSHOT_DIRS:
        files += [p for p in (root / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts
                  and p.suffix in (".py", ".yaml", ".yml", ".sh", ".txt", ".toml", "") ]
    return sorted(files)


def code_snapshot(dest: Path, root: Path | None = None) -> str:
    """Write a tar.gz of the framework source to ``dest``; return a content hash of the sources.

    Provenance independent of git: valid even for uncommitted changes or a repository without commits.
    """
    import hashlib
    import tarfile

    root = root or repo_root()
    h = hashlib.sha256()
    files = source_files(root)
    with tarfile.open(dest, "w:gz") as tar:
        for f in files:
            rel = f.relative_to(root).as_posix()
            h.update(rel.encode())
            h.update(f.read_bytes())
            tar.add(f, arcname=rel)
    return h.hexdigest()
