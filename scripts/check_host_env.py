#!/usr/bin/env python3
"""Read-only host environment verification for ProvenanceFS v2.

Checks real runtime prerequisites without modifying any system file:
1. Python >= 3.11 and mfusepy==3.1.1 availability
2. Btrfs filesystem and live Linux FICLONE (reflink) ioctl support
3. gcc -std=c11 -O2 -Wall -Wextra -Werror -static compilation, execution, and static ELF check
4. Docker CLI + daemon connectivity
5. fusermount3 availability
6. /etc/fuse.conf user_allow_other status (read-only; prints exact one-time setup command if unset)
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Linux ioctl number: _IOW(0x94, 9, int) = 0x40049409
FICLONE_IOCTL = 0x40049409
ELF_MAGIC = b"\x7fELF"
PT_INTERP = 3


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Single host environment check outcome."""

    name: str
    status: str  # "ok" | "warn" | "fail"
    summary: str
    details: dict[str, Any]
    remediation: str | None = None


def _run_cmd(cmd: list[str], *, timeout: float = 15.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out after {timeout}s"


def is_static_elf(binary_path: Path) -> tuple[bool, str]:
    """Inspect ELF64 program headers in pure Python to verify static linkage (no PT_INTERP)."""
    data = binary_path.read_bytes()
    if len(data) < 64 or data[:4] != ELF_MAGIC:
        return False, "not an ELF binary"
    ei_class = data[4]
    ei_data = data[5]
    if ei_class != 2 or ei_data != 1:
        return False, f"unexpected ELF class/endianness ({ei_class}/{ei_data})"
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    for idx in range(e_phnum):
        offset = e_phoff + idx * e_phentsize
        if offset + 4 > len(data):
            break
        p_type = struct.unpack_from("<I", data, offset)[0]
        if p_type == PT_INTERP:
            return False, "dynamic ELF (PT_INTERP present)"
    return True, f"static ELF64 ({len(data)} bytes, {e_phnum} program headers, no PT_INTERP)"


def parse_fuse_conf_user_allow_other(content: str) -> bool:
    """Return True if `/etc/fuse.conf` contains an active uncommented `user_allow_other` line."""
    for raw_line in content.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line == "user_allow_other":
            return True
    return False


def check_python_and_mfusepy() -> CheckResult:
    ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    min_py = (3, 11)
    if (sys.version_info.major, sys.version_info.minor) < min_py:
        return CheckResult(
            name="python_env",
            status="fail",
            summary=f"Python {ver} is older than required >= 3.11",
            details={"python": ver},
            remediation="Run with `uv run python scripts/check_host_env.py` using Python >= 3.11.",
        )
    try:
        mfusepy_ver = importlib.metadata.version("mfusepy")
    except importlib.metadata.PackageNotFoundError:
        return CheckResult(
            name="python_env",
            status="warn",
            summary=f"Python {ver} ok, but mfusepy is not installed in active interpreter",
            details={"python": ver, "mfusepy": None},
            remediation="Run `uv sync` and invoke via `uv run python scripts/check_host_env.py`.",
        )
    status = "ok" if mfusepy_ver == "3.1.1" else "warn"
    return CheckResult(
        name="python_env",
        status=status,
        summary=f"Python {ver}, mfusepy=={mfusepy_ver}",
        details={"python": ver, "mfusepy": mfusepy_ver},
        remediation=None if status == "ok" else "Pin mfusepy==3.1.1 via `uv sync`.",
    )


def check_btrfs_ficlone(target_dir: Path) -> CheckResult:
    rc, fstype_out, _ = _run_cmd(["stat", "-f", "-c", "%T", str(target_dir)])
    fstype = fstype_out.lower() if rc == 0 else "unknown"
    try:
        with tempfile.TemporaryDirectory(prefix="pf-ficlone-check-", dir=target_dir) as tmp:
            src = Path(tmp) / "src.bin"
            dst = Path(tmp) / "dst.bin"
            src.write_bytes(b"provenancefs-ficlone-probe" * 1024)
            with src.open("rb") as src_f, dst.open("wb") as dst_f:
                fcntl.ioctl(dst_f.fileno(), FICLONE_IOCTL, src_f.fileno())
            identical = dst.read_bytes() == src.read_bytes()
    except OSError as exc:
        return CheckResult(
            name="btrfs_ficlone",
            status="warn",
            summary=f"FICLONE ioctl unavailable on {target_dir} (fs={fstype}): {exc}",
            details={"target_dir": str(target_dir), "filesystem": fstype, "ficlone": False, "error": str(exc)},
            remediation="Place CAS storage on a Btrfs or XFS(reflink) mount for O(1) copy-on-write.",
        )
    if not identical:
        return CheckResult(
            name="btrfs_ficlone",
            status="fail",
            summary=f"FICLONE completed but cloned payload mismatch on {target_dir}",
            details={"target_dir": str(target_dir), "filesystem": fstype, "ficlone": False},
        )
    return CheckResult(
        name="btrfs_ficlone",
        status="ok",
        summary=f"FICLONE reflink verified on {target_dir} (fs={fstype})",
        details={"target_dir": str(target_dir), "filesystem": fstype, "ficlone": True},
    )


def check_gcc_static() -> CheckResult:
    gcc_path = shutil.which("gcc")
    if not gcc_path:
        return CheckResult(
            name="gcc_static",
            status="fail",
            summary="gcc not found on PATH",
            details={"gcc": None},
            remediation="Install gcc and glibc static libraries (glibc-static / libc.a).",
        )
    rc_v, ver_out, ver_err = _run_cmd([gcc_path, "--version"])
    ver_line = (ver_out or ver_err).splitlines()[0] if (ver_out or ver_err) else "unknown"
    if rc_v != 0:
        return CheckResult(
            name="gcc_static",
            status="fail",
            summary=f"gcc --version failed (rc={rc_v})",
            details={"gcc": gcc_path, "stderr": ver_err},
        )

    probe_c = '#include <stdio.h>\nint main(void) { puts("pf-static-ok"); return 0; }\n'
    with tempfile.TemporaryDirectory(prefix="pf-gcc-static-") as tmp:
        src = Path(tmp) / "probe.c"
        exe = Path(tmp) / "probe"
        src.write_text(probe_c, encoding="utf-8")
        t0 = time.monotonic()
        rc_c, _, comp_err = _run_cmd(
            [gcc_path, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-static", str(src), "-o", str(exe)]
        )
        compile_ms = round((time.monotonic() - t0) * 1000, 1)
        if rc_c != 0:
            return CheckResult(
                name="gcc_static",
                status="fail",
                summary=f"gcc -static compile failed (rc={rc_c})",
                details={"gcc": gcc_path, "version": ver_line, "compile_ms": compile_ms, "stderr": comp_err},
                remediation="Verify static libc (libc.a) is installed so `gcc -static` succeeds.",
            )
        static_ok, elf_info = is_static_elf(exe)
        rc_r, run_out, run_err = _run_cmd([str(exe)])
        if not static_ok or rc_r != 0 or run_out != "pf-static-ok":
            return CheckResult(
                name="gcc_static",
                status="fail",
                summary=f"compiled probe failed verification ({elf_info}, rc={rc_r})",
                details={
                    "gcc": gcc_path,
                    "version": ver_line,
                    "compile_ms": compile_ms,
                    "elf": elf_info,
                    "stdout": run_out,
                    "stderr": run_err,
                },
            )
        return CheckResult(
            name="gcc_static",
            status="ok",
            summary=f"{ver_line}; {elf_info}; compiled in {compile_ms} ms",
            details={"gcc": gcc_path, "version": ver_line, "compile_ms": compile_ms, "elf": elf_info},
        )


def check_docker() -> CheckResult:
    docker_path = shutil.which("docker")
    if not docker_path:
        return CheckResult(
            name="docker",
            status="fail",
            summary="docker binary not found on PATH",
            details={"docker": None},
            remediation="Install Docker Engine and grant current user access to /run/docker.sock.",
        )
    rc_v, ver_out, ver_err = _run_cmd([docker_path, "--version"])
    rc_i, srv_out, srv_err = _run_cmd([docker_path, "info", "--format", "{{.ServerVersion}}"])
    if rc_v != 0 or rc_i != 0:
        return CheckResult(
            name="docker",
            status="fail",
            summary=f"docker daemon unreachable (rc={rc_i}): {srv_err or ver_err}",
            details={"docker": docker_path, "client": ver_out, "error": srv_err or ver_err},
            remediation="Ensure dockerd is running and user has /run/docker.sock access (e.g. `sudo setfacl -m u:$USER:rw /run/docker.sock`).",
        )
    return CheckResult(
        name="docker",
        status="ok",
        summary=f"{ver_out} (daemon {srv_out})",
        details={"docker": docker_path, "client": ver_out, "server_version": srv_out},
    )


def check_fusermount3() -> CheckResult:
    fm_path = shutil.which("fusermount3")
    if not fm_path:
        return CheckResult(
            name="fusermount3",
            status="fail",
            summary="fusermount3 not found on PATH",
            details={"fusermount3": None},
            remediation="Install fuse3 package providing `fusermount3`.",
        )
    rc, out, err = _run_cmd([fm_path, "--version"])
    if rc != 0:
        return CheckResult(
            name="fusermount3",
            status="fail",
            summary=f"fusermount3 --version failed (rc={rc}): {err}",
            details={"fusermount3": fm_path, "error": err},
        )
    return CheckResult(
        name="fusermount3",
        status="ok",
        summary=out,
        details={"fusermount3": fm_path, "version": out},
    )


def check_fuse_user_allow_other(fuse_conf_path: Path = Path("/etc/fuse.conf")) -> CheckResult:
    if not fuse_conf_path.exists():
        return CheckResult(
            name="fuse_user_allow_other",
            status="warn",
            summary=f"{fuse_conf_path} does not exist (user_allow_other disabled)",
            details={"path": str(fuse_conf_path), "exists": False, "user_allow_other": False},
            remediation="One-time host setup: `echo 'user_allow_other' | sudo tee -a /etc/fuse.conf`",
        )
    try:
        content = fuse_conf_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return CheckResult(
            name="fuse_user_allow_other",
            status="warn",
            summary=f"cannot read {fuse_conf_path}: {exc}",
            details={"path": str(fuse_conf_path), "readable": False, "user_allow_other": False},
            remediation="Verify permissions on /etc/fuse.conf and ensure `user_allow_other` is uncommented.",
        )
    enabled = parse_fuse_conf_user_allow_other(content)
    if enabled:
        return CheckResult(
            name="fuse_user_allow_other",
            status="ok",
            summary=f"user_allow_other is enabled in {fuse_conf_path}",
            details={"path": str(fuse_conf_path), "exists": True, "user_allow_other": True},
        )
    return CheckResult(
        name="fuse_user_allow_other",
        status="warn",
        summary=f"user_allow_other is NOT enabled in {fuse_conf_path} (required for native container USER + FUSE allow_other)",
        details={"path": str(fuse_conf_path), "exists": True, "user_allow_other": False},
        remediation=(
            "One-time host setup (this script never modifies system files):\n"
            "  sudo sed -i 's/^#\\s*user_allow_other/user_allow_other/' /etc/fuse.conf\n"
            "  # Or if the line is absent: echo 'user_allow_other' | sudo tee -a /etc/fuse.conf\n"
            "Note: unprivileged `--user <host_uid>` fallback works without user_allow_other."
        ),
    )


def run_all_checks(
    *,
    workspace_dir: Path | None = None,
    fuse_conf_path: Path = Path("/etc/fuse.conf"),
) -> list[CheckResult]:
    target = (workspace_dir or Path.cwd()).resolve()
    if not target.exists():
        target = Path.home()
    return [
        check_python_and_mfusepy(),
        check_btrfs_ficlone(target),
        check_gcc_static(),
        check_docker(),
        check_fusermount3(),
        check_fuse_user_allow_other(fuse_conf_path),
    ]


def format_report(results: list[CheckResult]) -> str:
    tag_map = {"ok": "[PASS]", "warn": "[WARN]", "fail": "[FAIL]"}
    lines = ["ProvenanceFS Host Environment Check", "=" * 38]
    for item in results:
        lines.append(f"{tag_map.get(item.status, '[????]')} {item.name}: {item.summary}")
        if item.remediation:
            for rem_line in item.remediation.splitlines():
                lines.append(f"       -> {rem_line}")
    counts = {k: sum(1 for r in results if r.status == k) for k in ("ok", "warn", "fail")}
    lines.append("-" * 38)
    lines.append(f"Summary: {counts['ok']} pass, {counts['warn']} warn, {counts['fail']} fail")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only host environment verification for ProvenanceFS v2.")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(os.getcwd()),
        help="Directory on which to probe Btrfs/FICLONE support (default: current directory).",
    )
    parser.add_argument(
        "--fuse-conf",
        type=Path,
        default=Path("/etc/fuse.conf"),
        help="Path to fuse.conf to inspect read-only (default: /etc/fuse.conf).",
    )
    parser.add_argument("--json", action="store_true", help="Output structured JSON report.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero on warnings as well as failures.",
    )
    args = parser.parse_args(argv)
    results = run_all_checks(workspace_dir=args.workspace, fuse_conf_path=args.fuse_conf)
    if args.json:
        print(json.dumps({"checks": [asdict(r) for r in results]}, indent=2, ensure_ascii=False))
    else:
        print(format_report(results))
    if any(r.status == "fail" for r in results):
        return 1
    if args.strict and any(r.status != "ok" for r in results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
