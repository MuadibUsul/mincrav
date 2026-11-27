"""Google Drive for Desktop Auto-Discovery & Bidirectional Sync Workspace (`drive_sync.py`).

Detects Windows / macOS Google Drive for Desktop (`DriveFS`) mounts (`My Drive`, `我的云端硬盘`,
or volume label `Google Drive`) so Colab render bundles and rendered shot results sync automatically
without manual browser upload/download!
"""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

_DRIVE_FOLDER_NAMES = ("My Drive", "我的云端硬盘", "云端硬盘", "Google Drive")


@dataclass(frozen=True)
class DriveSyncStatus:
    drive_fs_installed: bool
    drive_mounted: bool
    detected_drive_root: Optional[str]
    active_sync_dir: str
    jobs_dir: str
    results_dir: str
    using_local_staging_fallback: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _is_drivefs_installed() -> bool:
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app and (Path(local_app) / "Google" / "DriveFS").is_dir():
            return True
        prog = os.environ.get("ProgramFiles", "C:/Program Files")
        if (Path(prog) / "Google" / "Drive File Stream").is_dir():
            return True
    elif sys.platform == "darwin":
        if Path("/Applications/Google Drive.app").exists():
            return True
    return False


def _probe_windows_drive_roots() -> List[Path]:
    candidates: List[Path] = []
    if sys.platform != "win32":
        return candidates
    try:
        bitmask = ctypes.windll.kernel32.GetLogicalDrives()
    except Exception:
        bitmask = 0

    for idx in range(3, 26):  # Skip A:, B:, C: for virtual DriveFS letter scan
        if not (bitmask & (1 << idx)):
            continue
        drv = f"{chr(65 + idx)}:/"
        drv_path = Path(drv)
        try:
            vname = ctypes.create_unicode_buffer(261)
            ok = ctypes.windll.kernel32.GetVolumeInformationW(drv, vname, 261, None, None, None, None, 0)
            vol_label = (vname.value or "").lower() if ok else ""
            for sub in _DRIVE_FOLDER_NAMES:
                sub_p = drv_path / sub
                if sub_p.is_dir():
                    candidates.append(sub_p)
            if "google" in vol_label or "drive" in vol_label or "云端" in vol_label:
                if drv_path.is_dir() and drv_path not in candidates:
                    candidates.append(drv_path)
        except Exception:
            continue
    return candidates


def detect_google_drive_root() -> Optional[Path]:
    """Locate the mounted `My Drive` / `我的云端硬盘` directory if Google Drive Desktop is active."""
    win_hits = _probe_windows_drive_roots()
    if win_hits:
        return win_hits[0]

    home = Path.home()
    for sub in _DRIVE_FOLDER_NAMES:
        cand = home / sub
        if cand.is_dir():
            return cand

    if sys.platform == "darwin":
        cloud_storage = home / "Library" / "CloudStorage"
        if cloud_storage.is_dir():
            for p in sorted(cloud_storage.glob("GoogleDrive-*")):
                for sub in _DRIVE_FOLDER_NAMES:
                    if (p / sub).is_dir():
                        return p / sub
    return None


def resolve_colab_sync_workspace(
    project_root: Path,
    configured_sync_dir: str = "",
) -> DriveSyncStatus:
    """Resolve `<My Drive>/MC_AutoStudio` when mounted, or fall back cleanly to `output/colab_packs`."""
    installed = _is_drivefs_installed()
    explicit = (configured_sync_dir or "").strip()

    if explicit:
        sync_base = Path(explicit).expanduser().resolve()
        try:
            jobs_d = sync_base / "jobs"
            res_d = sync_base / "results"
            jobs_d.mkdir(parents=True, exist_ok=True)
            res_d.mkdir(parents=True, exist_ok=True)
            return DriveSyncStatus(
                drive_fs_installed=installed,
                drive_mounted=True,
                detected_drive_root=str(sync_base),
                active_sync_dir=str(sync_base),
                jobs_dir=str(jobs_d),
                results_dir=str(res_d),
                using_local_staging_fallback=False,
            )
        except Exception:
            pass

    detected = detect_google_drive_root()
    if detected is not None:
        try:
            sync_base = detected / "MC_AutoStudio"
            jobs_d = sync_base / "jobs"
            res_d = sync_base / "results"
            jobs_d.mkdir(parents=True, exist_ok=True)
            res_d.mkdir(parents=True, exist_ok=True)
            return DriveSyncStatus(
                drive_fs_installed=True,
                drive_mounted=True,
                detected_drive_root=str(detected),
                active_sync_dir=str(sync_base),
                jobs_dir=str(jobs_d),
                results_dir=str(res_d),
                using_local_staging_fallback=False,
            )
        except Exception:
            pass

    fallback_base = (project_root.resolve() / "output" / "colab_packs").resolve()
    jobs_fb = fallback_base / "jobs"
    res_fb = fallback_base / "results"
    jobs_fb.mkdir(parents=True, exist_ok=True)
    res_fb.mkdir(parents=True, exist_ok=True)
    return DriveSyncStatus(
        drive_fs_installed=installed,
        drive_mounted=False,
        detected_drive_root=str(detected) if detected else None,
        active_sync_dir=str(fallback_base),
        jobs_dir=str(jobs_fb),
        results_dir=str(res_fb),
        using_local_staging_fallback=True,
    )
