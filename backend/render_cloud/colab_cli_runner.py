"""Official Google Colab CLI (`googlecolab/google-colab-cli`) Ephemeral Cloud GPU Runner.

Bridges MC-AutoStudio on Windows transparently through WSL2 (`wsl -d Ubuntu -- colab ...`)
while running natively on Linux/macOS! Enables one-command ephemeral T4/L4/A100 GPU execution:
- Provision VM -> Upload & run local script (e.g. IndexTTS-2 FP16 40-step batch or Blender Cycles)
- Pull back outputs -> Auto-terminate VM so zero Colab compute units are wasted!
"""

from __future__ import annotations

import os
import platform
import shlex
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from backend.config import PROJECT_ROOT


@dataclass
class ColabCLIStatus:
    available: bool
    mode: str  # "native" | "wsl2" | "unavailable"
    wsl_distro: str
    colab_binary: str
    install_hint: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ColabRunResult:
    returncode: int
    gpu: str
    command: List[str]
    elapsed_sec: float
    stdout_tail: str
    stderr_tail: str


def windows_to_wsl_path(path: Path | str) -> str:
    """Convert a Windows path (`E:\\Codes\\mincrav\\a.py`) into its WSL2 mount path (`/mnt/e/Codes/mincrav/a.py`)."""
    raw = str(path).strip()
    if raw.startswith("/"):
        return raw
    norm = raw.replace("\\", "/")
    if len(norm) >= 2 and norm[1] == ":":
        drive = norm[0].lower()
        rest = norm[2:].lstrip("/")
        return f"/mnt/{drive}/{rest}"
    return norm


def _is_windows() -> bool:
    return platform.system().lower().startswith("win")


def _find_native_colab_binary() -> str:
    """Locate a native `colab` / `colab.exe` binary on PATH or standard `uv`/`pipx` bin dirs."""
    direct = shutil.which("colab")
    if direct:
        return direct
    exe_names = ("colab.exe", "colab") if _is_windows() else ("colab",)
    candidate_dirs = [Path.home() / ".local" / "bin"]
    user_prof = os.environ.get("USERPROFILE", "").strip()
    if user_prof:
        candidate_dirs.append(Path(user_prof) / ".local" / "bin")
    for d in candidate_dirs:
        for name in exe_names:
            cand = d / name
            if cand.is_file():
                return str(cand)
    return ""


def probe_colab_cli_status(
    *,
    wsl_distro: str = "Ubuntu",
    runner: Optional[Callable[..., Any]] = None,
) -> ColabCLIStatus:
    """Detect whether `google-colab-cli` (`colab`) is available natively or inside WSL2 on Windows."""
    run_fn = runner or subprocess.run
    native = _find_native_colab_binary()
    if native:
        return ColabCLIStatus(
            available=True,
            mode="native",
            wsl_distro="",
            colab_binary=native,
            install_hint="",
        )
    if not _is_windows():
        return ColabCLIStatus(
            available=False,
            mode="unavailable",
            wsl_distro="",
            colab_binary="",
            install_hint="uv tool install google-colab-cli  # or: pip install google-colab-cli",
        )

    # Fallback on Windows host when native `colab.exe` is not installed: probe WSL2
    wsl_exe = shutil.which("wsl")
    if not wsl_exe:
        return ColabCLIStatus(
            available=False,
            mode="unavailable",
            wsl_distro=wsl_distro,
            colab_binary="",
            install_hint="uv tool install --python 3.12 google-colab-cli",
        )
    try:
        proc = run_fn(
            [wsl_exe, "-d", wsl_distro, "--", "bash", "-lc", 'export PATH="$HOME/.local/bin:$PATH"; command -v colab || true'],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        found = (getattr(proc, "stdout", "") or "").strip()
        if found:
            return ColabCLIStatus(
                available=True,
                mode="wsl2",
                wsl_distro=wsl_distro,
                colab_binary=found,
                install_hint="",
            )
    except Exception:
        pass

    return ColabCLIStatus(
        available=False,
        mode="unavailable",
        wsl_distro=wsl_distro,
        colab_binary="",
        install_hint="uv tool install --python 3.12 google-colab-cli",
    )


class ColabCLIRunner:
    """Executes ephemeral cloud GPU jobs via `googlecolab/google-colab-cli` (native or WSL2)."""

    def __init__(
        self,
        *,
        project_root: Path = PROJECT_ROOT,
        wsl_distro: str = "Ubuntu",
        default_gpu: str = "L4",
        runner: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.wsl_distro = wsl_distro
        self.default_gpu = default_gpu
        self._runner = runner or subprocess.run

    def _should_use_wsl(self, use_wsl: Optional[bool]) -> bool:
        if use_wsl is not None:
            return bool(use_wsl)
        if not _is_windows():
            return False
        return not bool(_find_native_colab_binary())

    def build_command(
        self,
        subcommand_args: Sequence[str],
        *,
        use_wsl: Optional[bool] = None,
    ) -> List[str]:
        """Build the host subprocess command invoking `colab` natively or via WSL2."""
        via_wsl = self._should_use_wsl(use_wsl)
        if not via_wsl:
            colab_bin = _find_native_colab_binary() or "colab"
            return [colab_bin, *list(subcommand_args)]
        wsl_cwd = windows_to_wsl_path(self.project_root)
        quoted = " ".join(shlex.quote(a) for a in subcommand_args)
        bash_cmd = f'export PATH="$HOME/.local/bin:$PATH" && cd {shlex.quote(wsl_cwd)} && colab {quoted}'
        return ["wsl", "-d", self.wsl_distro, "--", "bash", "-lc", bash_cmd]

    def run_ephemeral_script(
        self,
        script_path: Path,
        script_args: Sequence[str] = (),
        *,
        gpu: Optional[str] = None,
        high_mem: bool = False,
        keep_session: bool = False,
        timeout_sec: float = 1800.0,
        use_wsl: Optional[bool] = None,
    ) -> ColabRunResult:
        """Provision a Colab GPU VM, run `script_path` with `script_args`, and auto-stop on exit."""
        via_wsl = self._should_use_wsl(use_wsl)
        target_gpu = (gpu or self.default_gpu or "L4").strip()
        abs_script = script_path.resolve()
        if not abs_script.is_file():
            raise FileNotFoundError(f"Colab job script not found: {abs_script}")

        eff_script = windows_to_wsl_path(abs_script) if via_wsl else str(abs_script)
        sub_args: List[str] = ["run", "--gpu", target_gpu]
        if high_mem:
            sub_args.append("--high-mem")
        if keep_session:
            sub_args.append("--keep")
        sub_args.append(eff_script)
        for a in script_args:
            # Auto-convert Windows path arguments that exist under project_root when invoking via WSL2
            if via_wsl and len(a) >= 2 and a[1] == ":":
                sub_args.append(windows_to_wsl_path(a))
            else:
                sub_args.append(str(a))

        cmd = self.build_command(sub_args, use_wsl=via_wsl)
        t0 = time.monotonic()
        proc = self._runner(
            cmd,
            cwd=str(self.project_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        elapsed = round(time.monotonic() - t0, 3)
        stdout = str(getattr(proc, "stdout", "") or "")
        stderr = str(getattr(proc, "stderr", "") or "")
        rc = int(getattr(proc, "returncode", 1))
        if rc != 0:
            raise RuntimeError(
                f"google-colab-cli job failed (exit {rc}, gpu={target_gpu}):\n{stderr[-600:] or stdout[-600:]}"
            )
        return ColabRunResult(
            returncode=rc,
            gpu=target_gpu,
            command=cmd,
            elapsed_sec=elapsed,
            stdout_tail=stdout[-800:],
            stderr_tail=stderr[-400:],
        )
