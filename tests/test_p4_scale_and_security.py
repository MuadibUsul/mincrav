"""P4 Verification Suite: 65-Asset / 30-Motion Scale Inventory, Crash-Resumable PNG Recovery & Security/License Audit."""

from __future__ import annotations

import json
from pathlib import Path

from backend.ber.worker import BERWorker
from backend.config import PROJECT_ROOT
from backend.security.auditor import SecurityAndLicenseAuditor
from backend.vsdl.models import VSDLDocument


class TestP4ScaleSecurityAndCrashRecovery:
    def test_mvp_asset_and_motion_scale_targets_met(self) -> None:
        reg = json.loads((PROJECT_ROOT / "assets" / "registry" / "index.json").read_text(encoding="utf-8"))
        mot = json.loads((PROJECT_ROOT / "assets" / "motions" / "catalog.json").read_text(encoding="utf-8"))
        assets = reg["assets"]
        chars = [a for a in assets if a["type"] == "character"]
        envs = [a for a in assets if a["type"] == "environment"]
        props = [a for a in assets if a["type"] == "prop"]

        assert len(chars) >= 5
        assert len(envs) >= 10
        assert len(props) >= 50
        assert len(mot["clips"]) >= 30

    def test_security_and_commercial_license_auditor_passes_100_percent(self, tmp_path: Path) -> None:
        auditor = SecurityAndLicenseAuditor(PROJECT_ROOT)
        report_file = tmp_path / "security_audit.json"
        report = auditor.run_full_audit(write_report_path=report_file)

        assert report.passed is True
        assert report.adr010_no_arbitrary_exec is True
        assert report.sandbox_confinement_ok is True
        assert report.total_assets_scanned >= 65
        assert report.hash_verified_assets == report.total_assets_scanned
        assert report.commercial_safe_assets == report.total_assets_scanned
        assert report_file.is_file()

    def test_chaos_crash_injection_resumes_interrupted_shot_without_touching_completed_shot(self, tmp_path: Path) -> None:
        """MVP验收表 item 9: Simulate mid-shot crash on Shot 2; verify Shot 1 hits cache & Shot 2 resumes remaining PNGs."""
        doc = VSDLDocument.model_validate(
            {
                "schema_version": "0.1.0",
                "project_id": "chaos_resume_test",
                "film": {"title": "Chaos Resume", "fps": 12, "duration_frames": 8, "resolution": [256, 256]},
                "assets": [
                    {"id": "boy", "uri": "asset://characters/boy_explorer_001@1.0.0", "type": "character", "rig_profile": "voxel_humanoid_v1"},
                    {"id": "cabin", "uri": "asset://environments/cabin_wood_001@1.0.0", "type": "environment"},
                ],
                "shots": [
                    {
                        "id": "shot_001",
                        "range": [0, 4],
                        "environment": "cabin",
                        "camera": {"position": [2.0, -5.0, 1.8], "look_at": [0.0, -1.0, 1.2]},
                        "characters": [{"asset": "boy", "instance_id": "actor_1", "position": [0.0, -3.0, 0.0], "actions": [{"clip": "idle", "range": [0, 4]}]}],
                    },
                    {
                        "id": "shot_002",
                        "range": [4, 8],
                        "environment": "cabin",
                        "camera": {"position": [-1.8, -4.0, 1.6], "look_at": [0.0, -1.0, 1.2]},
                        "characters": [{"asset": "boy", "instance_id": "actor_1", "position": [0.0, -2.0, 0.0], "actions": [{"clip": "nod", "range": [0, 4]}]}],
                    },
                ],
                "render": {"mode": "preview", "preview_resolution": [256, 256], "engine": "eevee"},
            }
        )
        worker = BERWorker(project_root=PROJECT_ROOT)
        build_dir = tmp_path / "chaos_build"

        # Initial clean build
        res1 = worker.build_project(doc, build_dir)
        assert res1.qa_passed is True

        # Inject simulated mid-render crash on `shot_002`: delete frames 3 & 4 + `shot_002.mp4`, mark `IN_PROGRESS`
        (build_dir / "frames" / "shot_002" / "frame_0003.png").unlink()
        (build_dir / "frames" / "shot_002" / "frame_0004.png").unlink()
        (build_dir / "shots" / "shot_002.mp4").unlink()
        cache_idx = json.loads((build_dir / "cache_index.json").read_text(encoding="utf-8"))
        cache_idx["shot_002"]["status"] = "IN_PROGRESS"
        (build_dir / "cache_index.json").write_text(json.dumps(cache_idx), encoding="utf-8")

        # Recovery run: `shot_001` must be CACHE_HIT (0.0s), `shot_002` must resume frames 1 & 2 (`resumed_frames == 2`)!
        res2 = worker.build_project(doc, build_dir, allow_partial_frame_resume=True)
        assert res2.qa_passed is True
        assert res2.cache_hits == ["shot_001"]
        s2_rec = next(r for r in res2.shots if r.shot_id == "shot_002")
        assert s2_rec.cache_status == "RESUMED"
        assert s2_rec.resumed_frames == 2
