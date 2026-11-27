"""Multi-Channel Shot Render Router & Cloud / Serverless Drivers (`channels.py`).

Supports 5 seamless execution modes over the exact same `ShotBuildManifest` contract:
- `local`: Local portable Blender 5.3 / resident daemon pool
- `remote_worker`: 1..N self-hosted GPU HTTP workers (AutoDL / Volcengine ECS / Aliyun / LAN workstations)
  with SHA-256 asset delta-sync (`0 bytes` re-upload for cached assets!)
- `serverless`: Instant burst fan-out across 8..32 GPUs via **RunPod Serverless** (`runsync` + `/status` poll)
  or **Modal** Web Endpoints
- `hybrid`: Dynamic Work-Stealing queue shared simultaneously between Cloud GPUs and Local GPU, sorted
  Longest-Shot-First (`LPT`), with automatic zero-downtime fallback to local if any remote node fails!
- `colab_pack`: Google One / Colab Compute-Unit offline/Drive-synced export & import workflow
"""

from __future__ import annotations

import base64
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import httpx

from backend.render_cloud.bundler import _sha256_file, collect_executor_python_closure, collect_referenced_asset_files


@dataclass(frozen=True)
class ShotRenderTask:
    project_id: str
    shot_id: str
    shot_hash: str
    fps: int
    local_frame_end: int
    transition_in: str
    manifest_path: Path
    manifest_dict: Dict[str, Any]
    blend_out: Path
    frames_dir: Path
    inspection_out: Path
    clip_out: Path


@dataclass
class ShotRenderOutcome:
    shot_id: str
    shot_hash: str
    channel_used: str
    worker_id: str
    elapsed_sec: float
    frame_durations: List[float] = field(default_factory=list)
    resumed_frames: int = 0
    frames_pruned: bool = False


def _materialize_cloud_payload_to_disk(
    payload: Dict[str, Any],
    task: ShotRenderTask,
) -> ShotRenderOutcome:
    """Validate and write returned `mp4_b64`, `inspection`, and retained `keyframes_b64` onto local build_dir."""
    if payload.get("shot_hash") and payload["shot_hash"] != task.shot_hash:
        raise RuntimeError(
            f"Cloud worker returned mismatched shot_hash for {task.shot_id}: "
            f"{payload.get('shot_hash')} != {task.shot_hash}"
        )

    mp4_b64 = payload.get("mp4_b64") or ""
    if not mp4_b64:
        raise RuntimeError(f"Cloud worker returned empty mp4_b64 for {task.shot_id}")
    mp4_bytes = base64.b64decode(mp4_b64)
    if len(mp4_bytes) < 512:
        raise RuntimeError(f"Cloud worker returned truncated MP4 ({len(mp4_bytes)} bytes) for {task.shot_id}")

    insp = payload.get("inspection")
    if not isinstance(insp, dict) or insp.get("active_camera") is None:
        raise RuntimeError(f"Cloud worker returned invalid scene inspection for {task.shot_id}")

    task.clip_out.parent.mkdir(parents=True, exist_ok=True)
    task.inspection_out.parent.mkdir(parents=True, exist_ok=True)
    task.frames_dir.mkdir(parents=True, exist_ok=True)

    task.clip_out.write_bytes(mp4_bytes)
    task.inspection_out.write_text(json.dumps(insp, ensure_ascii=False, indent=2), encoding="utf-8")

    keyframes_b64: Dict[str, str] = payload.get("keyframes_b64") or {}
    for fname, b64_png in keyframes_b64.items():
        safe_name = Path(fname).name
        if safe_name.startswith("frame_") and safe_name.endswith(".png") and b64_png:
            (task.frames_dir / safe_name).write_bytes(base64.b64decode(b64_png))

    return ShotRenderOutcome(
        shot_id=task.shot_id,
        shot_hash=task.shot_hash,
        channel_used=str(payload.get("channel") or "remote_worker"),
        worker_id=str(payload.get("worker_id") or "cloud_gpu"),
        elapsed_sec=round(float(payload.get("elapsed_sec") or 0.0), 3),
        frame_durations=[float(x) for x in (payload.get("frame_durations") or [])],
        resumed_frames=int(payload.get("resumed_frames") or 0),
        frames_pruned=True,
    )


def build_inline_files_payload(
    project_root: Path,
    manifest_dict: Dict[str, Any],
    only_rel_paths: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """Encode required assets & pure-stdlib BER executor files as `{rel_posix: base64}`."""
    root = project_root.resolve()
    asset_map = collect_referenced_asset_files(root, [manifest_dict])
    for py_p in collect_executor_python_closure(root):
        asset_map[py_p.relative_to(root).as_posix()] = py_p

    wanted = set(only_rel_paths) if only_rel_paths is not None else set(asset_map.keys())
    out: Dict[str, str] = {}
    for rel, abs_p in asset_map.items():
        if rel in wanted and abs_p.is_file():
            out[rel] = base64.b64encode(abs_p.read_bytes()).decode("ascii")
    return out


class RemoteHTTPWorkerDriver:
    """Client for 1..N self-hosted GPU Workers (`backend/render_cloud/remote_agent.py`) with SHA-256 delta sync."""

    def __init__(
        self,
        project_root: Path,
        endpoints: Sequence[str],
        api_key: str = "",
        timeout_sec: float = 900.0,
        http_post: Optional[Callable[..., httpx.Response]] = None,
        http_get: Optional[Callable[..., httpx.Response]] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.endpoints = [e.strip().rstrip("/") for e in endpoints if e and e.strip()]
        self.api_key = (api_key or "").strip()
        self.timeout_sec = timeout_sec
        self._post = http_post or httpx.post
        self._get = http_get or httpx.get
        self._rr_lock = threading.Lock()
        self._rr_idx = 0
        self._synced_endpoints: Dict[str, set[str]] = {}

    @property
    def is_configured(self) -> bool:
        return len(self.endpoints) > 0

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def probe_workers(self) -> List[Dict[str, Any]]:
        reports: List[Dict[str, Any]] = []
        for ep in self.endpoints:
            t0 = time.monotonic()
            try:
                resp = self._get(f"{ep}/health", headers=self._headers(), timeout=4.0)
                ok = resp.status_code == 200
                data = resp.json() if ok else {"detail": resp.text[:160]}
                reports.append(
                    {
                        "endpoint": ep,
                        "online": ok,
                        "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                        **data,
                    }
                )
            except Exception as exc:
                reports.append({"endpoint": ep, "online": False, "error": str(exc)[:160]})
        return reports

    def _pick_endpoint(self) -> str:
        with self._rr_lock:
            ep = self.endpoints[self._rr_idx % len(self.endpoints)]
            self._rr_idx += 1
            return ep

    def _delta_sync_endpoint(self, ep: str, manifest_dict: Dict[str, Any]) -> None:
        asset_map = collect_referenced_asset_files(self.project_root, [manifest_dict])
        for py_p in collect_executor_python_closure(self.project_root):
            asset_map[py_p.relative_to(self.project_root).as_posix()] = py_p

        digests = {rel: _sha256_file(p) for rel, p in asset_map.items()}
        resp = self._post(
            f"{ep}/v1/assets/check",
            headers=self._headers(),
            json={"digests": digests},
            timeout=20.0,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Worker asset check failed ({resp.status_code}): {resp.text[:200]}")
        missing: List[str] = resp.json().get("missing") or []
        if missing:
            files_b64 = build_inline_files_payload(self.project_root, manifest_dict, only_rel_paths=missing)
            up = self._post(
                f"{ep}/v1/assets/upload",
                headers=self._headers(),
                json={"files_b64": files_b64},
                timeout=120.0,
            )
            if up.status_code >= 400:
                raise RuntimeError(f"Worker asset upload failed ({up.status_code}): {up.text[:200]}")

    def render_shot(self, task: ShotRenderTask) -> ShotRenderOutcome:
        if not self.is_configured:
            raise RuntimeError("No remote_endpoints configured")
        ep = self._pick_endpoint()
        self._delta_sync_endpoint(ep, task.manifest_dict)
        t0 = time.monotonic()
        resp = self._post(
            f"{ep}/v1/render-shot",
            headers=self._headers(),
            json={
                "project_id": task.project_id,
                "shot_id": task.shot_id,
                "shot_hash": task.shot_hash,
                "transition_in": task.transition_in,
                "manifest": task.manifest_dict,
            },
            timeout=self.timeout_sec,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Remote worker {ep} HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        data.setdefault("channel", "remote_worker")
        data.setdefault("worker_id", ep)
        data.setdefault("elapsed_sec", round(time.monotonic() - t0, 3))
        return _materialize_cloud_payload_to_disk(data, task)


class RunPodServerlessDriver:
    """RunPod Serverless v2 Burst GPU Client (`RTX 4090` / `NVIDIA L4`)."""

    def __init__(
        self,
        project_root: Path,
        endpoint_id: str,
        api_key: str,
        timeout_sec: float = 900.0,
        http_post: Optional[Callable[..., httpx.Response]] = None,
        http_get: Optional[Callable[..., httpx.Response]] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.endpoint_id = (endpoint_id or "").strip()
        self.api_key = (api_key or "").strip()
        self.timeout_sec = timeout_sec
        self._post = http_post or httpx.post
        self._get = http_get or httpx.get

    @property
    def is_configured(self) -> bool:
        return bool(self.endpoint_id and self.api_key)

    def render_shot(self, task: ShotRenderTask) -> ShotRenderOutcome:
        if not self.is_configured:
            raise RuntimeError("RunPod Serverless endpoint_id or api_key not configured")
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        base_url = f"https://api.runpod.ai/v2/{self.endpoint_id}"
        files_b64 = build_inline_files_payload(self.project_root, task.manifest_dict)

        t0 = time.monotonic()
        resp = self._post(
            f"{base_url}/runsync",
            headers=headers,
            json={
                "input": {
                    "project_id": task.project_id,
                    "shot_id": task.shot_id,
                    "shot_hash": task.shot_hash,
                    "transition_in": task.transition_in,
                    "manifest": task.manifest_dict,
                    "files_b64": files_b64,
                }
            },
            timeout=min(95.0, self.timeout_sec),
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"RunPod runsync HTTP {resp.status_code}: {resp.text[:260]}")
        body = resp.json()
        job_id = body.get("id")
        status = body.get("status")

        while status in ("IN_QUEUE", "IN_PROGRESS") and job_id:
            if time.monotonic() - t0 > self.timeout_sec:
                raise RuntimeError(f"RunPod job {job_id} timed out after {self.timeout_sec}s")
            time.sleep(1.5)
            poll = self._get(f"{base_url}/status/{job_id}", headers=headers, timeout=20.0)
            if poll.status_code >= 400:
                raise RuntimeError(f"RunPod status HTTP {poll.status_code}: {poll.text[:200]}")
            body = poll.json()
            status = body.get("status")

        if status != "COMPLETED" or not isinstance(body.get("output"), dict):
            raise RuntimeError(f"RunPod job failed (status={status}): {str(body)[:280]}")
        out = dict(body["output"])
        out.setdefault("channel", "serverless_runpod")
        out.setdefault("worker_id", f"runpod:{self.endpoint_id}")
        out.setdefault("elapsed_sec", round(time.monotonic() - t0, 3))
        return _materialize_cloud_payload_to_disk(out, task)


class ModalServerlessDriver:
    """Modal Serverless GPU Web Endpoint Client (`L4` / `A10G` / `RTX 4090`)."""

    def __init__(
        self,
        project_root: Path,
        webhook_url: str,
        auth_token: str = "",
        timeout_sec: float = 900.0,
        http_post: Optional[Callable[..., httpx.Response]] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.webhook_url = (webhook_url or "").strip()
        self.auth_token = (auth_token or "").strip()
        self.timeout_sec = timeout_sec
        self._post = http_post or httpx.post

    @property
    def is_configured(self) -> bool:
        return bool(self.webhook_url)

    def render_shot(self, task: ShotRenderTask) -> ShotRenderOutcome:
        if not self.is_configured:
            raise RuntimeError("Modal webhook_url not configured")
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        files_b64 = build_inline_files_payload(self.project_root, task.manifest_dict)

        t0 = time.monotonic()
        resp = self._post(
            self.webhook_url,
            headers=headers,
            json={
                "project_id": task.project_id,
                "shot_id": task.shot_id,
                "shot_hash": task.shot_hash,
                "transition_in": task.transition_in,
                "manifest": task.manifest_dict,
                "files_b64": files_b64,
            },
            timeout=self.timeout_sec,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Modal endpoint HTTP {resp.status_code}: {resp.text[:260]}")
        out = resp.json()
        out.setdefault("channel", "serverless_modal")
        out.setdefault("worker_id", "modal_gpu")
        out.setdefault("elapsed_sec", round(time.monotonic() - t0, 3))
        return _materialize_cloud_payload_to_disk(out, task)


class RenderChannelRouter:
    """Dispatches `CACHE_MISS` shots across Local, Remote GPU Workers, Serverless Burst, or Hybrid Work-Stealing."""

    def __init__(
        self,
        project_root: Path,
        cluster_config: Any,
        local_shot_runner: Callable[[ShotRenderTask], ShotRenderOutcome],
        http_post: Optional[Callable[..., httpx.Response]] = None,
        http_get: Optional[Callable[..., httpx.Response]] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.cfg = cluster_config
        self.local_runner = local_shot_runner

        self.remote_driver = RemoteHTTPWorkerDriver(
            project_root=self.project_root,
            endpoints=getattr(cluster_config, "remote_endpoints", []) or [],
            api_key=getattr(cluster_config, "remote_api_key", ""),
            http_post=http_post,
            http_get=http_get,
        )
        self.runpod_driver = RunPodServerlessDriver(
            project_root=self.project_root,
            endpoint_id=getattr(cluster_config, "runpod_endpoint_id", ""),
            api_key=getattr(cluster_config, "runpod_api_key", ""),
            http_post=http_post,
            http_get=http_get,
        )
        self.modal_driver = ModalServerlessDriver(
            project_root=self.project_root,
            webhook_url=getattr(cluster_config, "modal_webhook_url", ""),
            auth_token=getattr(cluster_config, "modal_auth_token", ""),
            http_post=http_post,
        )

    def _active_cloud_fn(self) -> Optional[Callable[[ShotRenderTask], ShotRenderOutcome]]:
        mode = getattr(self.cfg, "mode", "local")
        sv_prov = getattr(self.cfg, "serverless_provider", "none")

        if mode == "remote_worker" and self.remote_driver.is_configured:
            return self.remote_driver.render_shot
        if mode == "serverless":
            if sv_prov == "runpod" and self.runpod_driver.is_configured:
                return self.runpod_driver.render_shot
            if sv_prov == "modal" and self.modal_driver.is_configured:
                return self.modal_driver.render_shot
        if mode == "hybrid":
            if self.remote_driver.is_configured:
                return self.remote_driver.render_shot
            if sv_prov == "runpod" and self.runpod_driver.is_configured:
                return self.runpod_driver.render_shot
            if sv_prov == "modal" and self.modal_driver.is_configured:
                return self.modal_driver.render_shot
        return None

    def execute_batch(
        self,
        tasks: Sequence[ShotRenderTask],
        local_parallelism: int = 1,
        on_shot_done: Optional[Callable[[ShotRenderOutcome], None]] = None,
    ) -> Dict[str, ShotRenderOutcome]:
        """Execute all `tasks` with LPT priority ordering, cloud concurrency & automatic local fallback."""
        if not tasks:
            return {}

        cloud_fn = self._active_cloud_fn()
        mode = getattr(self.cfg, "mode", "local")
        fallback_local = bool(getattr(self.cfg, "fallback_to_local", True))
        max_cloud = max(1, int(getattr(self.cfg, "max_cloud_concurrency", 8)))

        # Pure local fast-path when mode is `local` (or cloud unconfigured with `fallback_to_local=True`)
        if cloud_fn is None:
            if mode in ("remote_worker", "serverless") and not fallback_local:
                raise RuntimeError(f"Render channel {mode!r} is selected but no cloud credentials/endpoints are configured")
            outcomes: Dict[str, ShotRenderOutcome] = {}
            for t in tasks:
                out = self.local_runner(t)
                outcomes[t.shot_id] = out
                if on_shot_done:
                    on_shot_done(out)
            return outcomes

        # Longest-Processing-Time-First (`LPT`) queue so heavy shots dispatch immediately to fast cloud GPUs!
        work_q: queue.Queue[ShotRenderTask] = queue.Queue()
        for t in sorted(tasks, key=lambda s: s.local_frame_end, reverse=True):
            work_q.put(t)

        results: Dict[str, ShotRenderOutcome] = {}
        errors: List[Exception] = []
        lock = threading.Lock()

        def _cloud_worker(slot_idx: int) -> None:
            while True:
                try:
                    item = work_q.get_nowait()
                except queue.Empty:
                    return
                try:
                    res = cloud_fn(item)
                except Exception as exc:
                    if fallback_local:
                        try:
                            res = self.local_runner(item)
                            res.channel_used = f"fallback_local(from_{mode})"
                        except Exception as local_exc:
                            with lock:
                                errors.append(local_exc)
                            work_q.task_done()
                            continue
                    else:
                        with lock:
                            errors.append(exc)
                        work_q.task_done()
                        continue
                with lock:
                    results[item.shot_id] = res
                if on_shot_done:
                    on_shot_done(res)
                work_q.task_done()

        def _local_steal_worker() -> None:
            while True:
                try:
                    item = work_q.get_nowait()
                except queue.Empty:
                    return
                try:
                    res = self.local_runner(item)
                except Exception as exc:
                    with lock:
                        errors.append(exc)
                    work_q.task_done()
                    continue
                with lock:
                    results[item.shot_id] = res
                if on_shot_done:
                    on_shot_done(res)
                work_q.task_done()

        threads: List[threading.Thread] = []
        n_cloud_threads = min(len(tasks), max_cloud)
        for i in range(n_cloud_threads):
            th = threading.Thread(target=_cloud_worker, args=(i,), daemon=True, name=f"cloud-render-{i}")
            threads.append(th)
            th.start()

        if mode == "hybrid":
            for j in range(max(1, local_parallelism)):
                lth = threading.Thread(target=_local_steal_worker, daemon=True, name=f"hybrid-local-{j}")
                threads.append(lth)
                lth.start()

        for th in threads:
            th.join()

        if errors:
            raise errors[0]
        return results
