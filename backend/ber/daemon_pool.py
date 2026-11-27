"""Persistent Resident Blender 5.3 Daemon Worker Pool (P4).

Eliminates the ~1.5s–2.2s cold-start overhead (`blender.exe` process spawn + Python VM + OCIO AgX + EEVEE Next
shader bootstrap) on multi-shot builds and Infinite Canvas `<1s` single-frame storyboard renders!

Security & Reliability Design:
- Binds strictly to `127.0.0.1` (loopback only) on an OS-assigned ephemeral TCP port.
- Authenticates every request with a per-daemon 128-bit cryptographic token (`secrets.token_hex(16)`).
- Automatically restarts crashed/timed-out workers and registers `atexit` cleanup so zero orphan processes remain.
"""

from __future__ import annotations

import atexit
import json
import queue
import secrets
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.config import PROJECT_ROOT, load_config


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class _DaemonSlot:
    slot_id: int
    port: int
    auth_token: str
    proc: subprocess.Popen[str]
    jobs_served: int = 0


class BlenderPersistentDaemonPool:
    """Thread-safe pool of warm headless Blender 5.3 daemons speaking authenticated JSON-over-TCP."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        blender_exe: Optional[Path] = None,
        max_workers: int = 1,
        startup_timeout_sec: float = 25.0,
    ) -> None:
        self.project_root = project_root.resolve()
        cfg = load_config(root=self.project_root)
        self.blender_exe = blender_exe or cfg.blender_executable(self.project_root)
        self.executor_script = (self.project_root / "backend" / "ber" / "executor.py").resolve()
        self.max_workers = max(1, int(max_workers))
        self.startup_timeout_sec = startup_timeout_sec

        self._lock = threading.Lock()
        self._available: queue.Queue[_DaemonSlot] = queue.Queue()
        self._all_slots: List[_DaemonSlot] = []
        self._closed = False
        atexit.register(self.shutdown)

    def _spawn_slot(self, slot_id: int) -> _DaemonSlot:
        if not self.blender_exe.is_file():
            raise RuntimeError(f"Blender executable missing at {self.blender_exe}")
        port = _find_free_loopback_port()
        token = secrets.token_hex(16)
        cmd = [
            str(self.blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(self.executor_script),
            "--",
            "--daemon-port",
            str(port),
            "--auth-token",
            token,
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.project_root),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        slot = _DaemonSlot(slot_id=slot_id, port=port, auth_token=token, proc=proc)

        # Wait until TCP port responds to authenticated `ping`
        deadline = time.monotonic() + self.startup_timeout_sec
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Blender daemon exited prematurely with code {proc.returncode}")
            try:
                resp = self._rpc(slot, {"cmd": "ping"}, timeout=1.2)
                if resp.get("status") == "pong":
                    return slot
            except Exception:
                time.sleep(0.08)

        proc.kill()
        raise RuntimeError(f"Blender daemon failed to become ready within {self.startup_timeout_sec}s")

    @staticmethod
    def _rpc(slot: _DaemonSlot, payload: Dict[str, Any], timeout: float = 300.0) -> Dict[str, Any]:
        req = {"auth_token": slot.auth_token, **payload}
        wire = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
        with socket.create_connection(("127.0.0.1", slot.port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(wire)
            buf = bytearray()
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                buf.extend(chunk)
                if b"\n" in chunk:
                    break
        line = buf.decode("utf-8", errors="replace").strip().splitlines()
        if not line:
            raise RuntimeError("Empty response from Blender daemon")
        return json.loads(line[-1])

    def _acquire_slot(self) -> _DaemonSlot:
        try:
            slot = self._available.get_nowait()
            if slot.proc.poll() is None:
                return slot
        except queue.Empty:
            pass

        with self._lock:
            if self._closed:
                raise RuntimeError("BlenderPersistentDaemonPool is shut down")
            if len(self._all_slots) < self.max_workers:
                new_slot = self._spawn_slot(len(self._all_slots))
                self._all_slots.append(new_slot)
                return new_slot

        slot = self._available.get(timeout=300.0)
        if slot.proc.poll() is not None:
            with self._lock:
                fresh = self._spawn_slot(slot.slot_id)
                self._all_slots[slot.slot_id] = fresh
                return fresh
        return slot

    def _release_slot(self, slot: _DaemonSlot, healthy: bool = True) -> None:
        if not healthy or self._closed:
            try:
                slot.proc.kill()
            except Exception:
                pass
            if not self._closed:
                try:
                    with self._lock:
                        fresh = self._spawn_slot(slot.slot_id)
                        self._all_slots[slot.slot_id] = fresh
                    self._available.put(fresh)
                except Exception:
                    pass
            return
        self._available.put(slot)

    def warmup(self) -> Dict[str, Any]:
        t0 = time.monotonic()
        slot = self._acquire_slot()
        ping_res = self._rpc(slot, {"cmd": "ping"}, timeout=5.0)
        self._release_slot(slot, healthy=True)
        return {
            "status": "warm",
            "port": slot.port,
            "pid": ping_res.get("pid"),
            "warmup_sec": round(time.monotonic() - t0, 3),
        }

    def render_shot(
        self,
        manifest_path: Path,
        blend_out: Path,
        frames_dir: Path,
        inspection_out: Path,
        only_frame: Optional[int] = None,
        clear_existing_frames: bool = True,
        timeout_sec: float = 3600.0,
    ) -> Tuple[float, List[float], int]:
        if clear_existing_frames and only_frame is None and frames_dir.is_dir():
            for old_png in frames_dir.glob("frame_*.png"):
                old_png.unlink(missing_ok=True)

        slot = self._acquire_slot()
        healthy = True
        t0 = time.monotonic()
        try:
            resp = self._rpc(
                slot,
                {
                    "cmd": "render_shot",
                    "manifest_path": str(manifest_path.resolve()),
                    "project_root": str(self.project_root),
                    "blend_out": str(blend_out.resolve()),
                    "frames_dir": str(frames_dir.resolve()),
                    "inspection_out": str(inspection_out.resolve()),
                    "only_frame": only_frame,
                },
                timeout=timeout_sec,
            )
            if resp.get("status") != "ok":
                raise RuntimeError(f"Blender daemon render error: {resp.get('error')}")
            slot.jobs_served += 1
            elapsed = round(time.monotonic() - t0, 3)
            ftimes = [float(x) for x in (resp.get("frame_durations") or [])]
            resumed = int(resp.get("resumed_count", 0))
            return elapsed, ftimes, resumed
        except Exception:
            healthy = False
            raise
        finally:
            self._release_slot(slot, healthy=healthy)

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            slots = list(self._all_slots)
            self._all_slots.clear()
        for sl in slots:
            if sl.proc.poll() is None:
                try:
                    self._rpc(sl, {"cmd": "shutdown"}, timeout=1.5)
                except Exception:
                    pass
                try:
                    sl.proc.terminate()
                    sl.proc.wait(timeout=2.0)
                except Exception:
                    try:
                        sl.proc.kill()
                    except Exception:
                        pass


_SHARED_POOL_LOCK = threading.Lock()
_SHARED_POOL: Optional[BlenderPersistentDaemonPool] = None


def get_shared_blender_daemon_pool(
    project_root: Path = PROJECT_ROOT,
    max_workers: int = 2,
) -> BlenderPersistentDaemonPool:
    global _SHARED_POOL
    with _SHARED_POOL_LOCK:
        if _SHARED_POOL is None or _SHARED_POOL._closed:
            _SHARED_POOL = BlenderPersistentDaemonPool(project_root=project_root, max_workers=max_workers)
        elif max_workers > _SHARED_POOL.max_workers:
            _SHARED_POOL.max_workers = max_workers
        return _SHARED_POOL
