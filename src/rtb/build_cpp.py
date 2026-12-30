"""Cross-platform C++17 build driver (MSVC on Windows, GCC/Clang -O3 on Linux/macOS)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CPP_SRC = ROOT / "src" / "cpp" / "core.cpp"
OUT_DIR = Path(__file__).resolve().parent


def library_path() -> Path:
    if sys.platform == "win32":
        return OUT_DIR / "rtb_core.dll"
    if sys.platform == "darwin":
        return OUT_DIR / "librtb_core.dylib"
    return OUT_DIR / "librtb_core.so"


def _find_vcvars64() -> Path | None:
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vs_root = Path(pf86) / "Microsoft Visual Studio"
    if vs_root.exists():
        matches = sorted(vs_root.glob("**/VC/Auxiliary/Build/vcvars64.bat"), reverse=True)
        if matches:
            return matches[0]
    return None


def build() -> Path:
    out = library_path()
    if sys.platform == "win32":
        cl = shutil.which("cl")
        if cl:
            subprocess.run(
                ["cl", "/nologo", "/O2", "/std:c++17", "/EHsc", "/LD", str(CPP_SRC), f"/Fe:{out}"],
                cwd=OUT_DIR,
                check=True,
            )
        else:
            vcvars = _find_vcvars64()
            if vcvars is None:
                raise RuntimeError("No MSVC cl.exe or vcvars64.bat found.")
            with tempfile.NamedTemporaryFile(mode="w", suffix=".cmd", dir=OUT_DIR, delete=False, encoding="ascii") as tf:
                tf.write("@echo off\r\n")
                tf.write(f'call "{vcvars}" >nul\r\n')
                tf.write(f'cl /nologo /O2 /std:c++17 /EHsc /LD "{CPP_SRC}" "/Fe:{out}"\r\n')
                bat = Path(tf.name)
            try:
                subprocess.run(["cmd", "/c", str(bat)], cwd=OUT_DIR, check=True)
            finally:
                if bat.exists():
                    bat.unlink()
        for ext in (".obj", ".exp", ".lib"):
            for base in (OUT_DIR / f"core{ext}", out.with_suffix(ext)):
                if base.exists():
                    base.unlink()
    else:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            raise RuntimeError("No g++ or clang++ found.")
        subprocess.run(
            [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-Wall", "-Wextra", str(CPP_SRC), "-o", str(out)],
            check=True,
        )
    print(f"Built native C++17 core: {out} ({out.stat().st_size:,} bytes)")
    return out


if __name__ == "__main__":
    build()
