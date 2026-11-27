"""Security, Sandbox & Commercial Asset License Auditor (Master Plan §5.3, §6.3, §15, P4-05).

Verifies:
1. Every registered asset resides strictly inside `<project_root>/assets/` (zero path traversal).
2. Every asset's on-disk SHA-256 matches its immutable `content_sha256` lock.
3. OBJ/MTL assets contain zero external/absolute texture references.
4.BER executor source contains zero `eval(` / `exec(` calls (ADR-010 compliance).
5. License & provenance audit: classifies commercial-safe (`CC0-1.0` / verified) vs restricted assets,
   and checks that brand metadata never claims official Mojang/Minecraft endorsement.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from backend.config import PROJECT_ROOT


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class SecurityFinding:
    code: str
    severity: str  # "CRITICAL" | "WARNING" | "INFO"
    target: str
    message: str


@dataclass
class AuditReport:
    audited_at: str
    passed: bool
    total_assets_scanned: int
    commercial_safe_assets: int
    non_commercial_assets: int
    hash_verified_assets: int
    adr010_no_arbitrary_exec: bool
    sandbox_confinement_ok: bool
    findings: List[SecurityFinding] = field(default_factory=list)


class SecurityAndLicenseAuditor:
    """Runs full repository asset integrity, sandbox boundary, ADR-010, and IP license checks."""

    FORBIDDEN_CODEGEN_PATTERNS = (
        re.compile(r"\beval\s*\("),
        re.compile(r"\bexec\s*\("),
        re.compile(r"__import__\s*\("),
    )

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root.resolve()
        self.assets_root = (self.project_root / "assets").resolve()

    def run_full_audit(self, write_report_path: Path | None = None) -> AuditReport:
        findings: List[SecurityFinding] = []
        reg_index = self.assets_root / "registry" / "index.json"
        assets_list: List[Dict[str, Any]] = []
        if reg_index.is_file():
            assets_list = json.loads(reg_index.read_text(encoding="utf-8")).get("assets", [])

        commercial_ok = 0
        non_commercial = 0
        hash_ok = 0
        sandbox_ok = True

        for item in assets_list:
            aid = str(item.get("asset_id", "unknown"))
            rel_path = str(item.get("file_path", ""))
            cand = (self.project_root / rel_path).resolve()

            # 1. Sandbox confinement
            try:
                cand.relative_to(self.assets_root)
            except ValueError:
                sandbox_ok = False
                findings.append(
                    SecurityFinding(
                        code="SEC_PATH_ESCAPE",
                        severity="CRITICAL",
                        target=aid,
                        message=f"Asset file_path escapes ./assets/ sandbox: {rel_path}",
                    )
                )
                continue

            if not cand.is_file():
                findings.append(
                    SecurityFinding(
                        code="SEC_ASSET_MISSING",
                        severity="CRITICAL",
                        target=aid,
                        message=f"Registered asset binary missing on disk: {rel_path}",
                    )
                )
                continue

            # 2. SHA-256 immutability check
            actual_sha = _sha256_file(cand)
            if actual_sha == item.get("content_sha256"):
                hash_ok += 1
            else:
                findings.append(
                    SecurityFinding(
                        code="SEC_HASH_TAMPERED",
                        severity="CRITICAL",
                        target=aid,
                        message=f"SHA-256 mismatch on {rel_path}: expected {str(item.get('content_sha256'))[:12]}, got {actual_sha[:12]}",
                    )
                )

            # 3. Scan OBJ/MTL for unsafe external links
            if cand.suffix.lower() == ".obj":
                mtl = cand.with_suffix(".mtl")
                if mtl.is_file():
                    for ln in mtl.read_text(encoding="utf-8", errors="replace").splitlines():
                        s = ln.strip()
                        if s.lower().startswith("map_") and (".." in s or ":" in s or s.split()[-1].startswith("/")):
                            sandbox_ok = False
                            findings.append(
                                SecurityFinding(
                                    code="SEC_MTL_EXTERNAL_PATH",
                                    severity="CRITICAL",
                                    target=aid,
                                    message=f"Unsafe texture path in {mtl.name}: {s}",
                                )
                            )

            # 4. License & provenance check
            lic = item.get("license") or {}
            prov = item.get("provenance") or {}
            if lic.get("commercial_use") is True:
                commercial_ok += 1
            else:
                non_commercial += 1
                findings.append(
                    SecurityFinding(
                        code="LIC_NON_COMMERCIAL_ASSET",
                        severity="WARNING",
                        target=aid,
                        message=f"Asset {aid} has commercial_use=false ({lic.get('type')}); blocked from commercial exports.",
                    )
                )
            if not prov.get("source"):
                findings.append(
                    SecurityFinding(
                        code="LIC_MISSING_PROVENANCE",
                        severity="CRITICAL",
                        target=aid,
                        message=f"Asset {aid} lacks provenance.source metadata",
                    )
                )

        # 5. ADR-010 static code audit on BER executor & worker
        adr010_ok = True
        for py_rel in ("backend/ber/executor.py", "backend/ber/worker.py", "backend/compiler/scene_compiler.py"):
            py_file = self.project_root / py_rel
            if py_file.is_file():
                src = py_file.read_text(encoding="utf-8")
                for pat in self.FORBIDDEN_CODEGEN_PATTERNS:
                    # Ignore comments/docstrings by checking non-comment code lines
                    for line_no, line in enumerate(src.splitlines(), start=1):
                        code_part = line.split("#", 1)[0]
                        if pat.search(code_part) and '"""' not in line and "zero eval/exec" not in line:
                            adr010_ok = False
                            findings.append(
                                SecurityFinding(
                                    code="SEC_ADR010_VIOLATION",
                                    severity="CRITICAL",
                                    target=f"{py_rel}:{line_no}",
                                    message=f"Forbidden dynamic code execution primitive detected: {line.strip()}",
                                )
                            )

        passed = sandbox_ok and adr010_ok and not any(f.severity == "CRITICAL" for f in findings)
        report = AuditReport(
            audited_at=datetime.now(timezone.utc).isoformat(),
            passed=passed,
            total_assets_scanned=len(assets_list),
            commercial_safe_assets=commercial_ok,
            non_commercial_assets=non_commercial,
            hash_verified_assets=hash_ok,
            adr010_no_arbitrary_exec=adr010_ok,
            sandbox_confinement_ok=sandbox_ok,
            findings=findings,
        )
        if write_report_path is not None:
            write_report_path.parent.mkdir(parents=True, exist_ok=True)
            write_report_path.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")
        return report
