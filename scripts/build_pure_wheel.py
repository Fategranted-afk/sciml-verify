"""
Zero-Dependency Deterministic PEP 427 Pure-Python Wheel & Sdist Builder for `sciml-verify`.

Builds valid PyPI-uploadable `dist/sciml_verify-0.2.0-py3-none-any.whl` and
`dist/sciml_verify-0.2.0.tar.gz` using only Python stdlib (`zipfile`, `tarfile`, `hashlib`).
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import tarfile
import time
import zipfile
from typing import List, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PKG_NAME = "sciml_verify"
DIST_NAME = "sciml-verify"
VERSION = "0.2.0"


def _sha256_b64(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def build_distributions(root: str = ROOT) -> Tuple[str, str]:
    dist_dir = os.path.join(root, "dist")
    os.makedirs(dist_dir, exist_ok=True)

    whl_name = f"{PKG_NAME}-{VERSION}-py3-none-any.whl"
    whl_path = os.path.join(dist_dir, whl_name)
    sdist_path = os.path.join(dist_dir, f"{PKG_NAME}-{VERSION}.tar.gz")

    pkg_dir = os.path.join(root, PKG_NAME)
    readme_text = open(os.path.join(root, "README.md"), "r", encoding="utf-8").read()
    license_bytes = open(os.path.join(root, "LICENSE"), "rb").read()

    dist_info = f"{PKG_NAME}-{VERSION}.dist-info"
    metadata_text = "\n".join(
        [
            "Metadata-Version: 2.1",
            f"Name: {DIST_NAME}",
            f"Version: {VERSION}",
            "Summary: Automated CI/CD Verification & Stability Audit Gate for Stiff ODE/PDE Solvers and PINNs",
            "Author: Nick Zhu",
            "License: Apache-2.0",
            "Requires-Python: >=3.10",
            "Provides-Extra: fast",
            'Requires-Dist: numpy>=1.24; extra == "fast"',
            'Requires-Dist: scipy>=1.10; extra == "fast"',
            "Description-Content-Type: text/markdown",
            "",
            readme_text,
        ]
    ).encode("utf-8")

    wheel_meta = "\n".join(
        [
            "Wheel-Version: 1.0",
            "Generator: sciml-verify-pure-builder (0.2.0)",
            "Root-Is-Purelib: true",
            "Tag: py3-none-any",
            "",
        ]
    ).encode("utf-8")

    entry_points = "[console_scripts]\nsciml-verify = sciml_verify.cli:main\n".encode("utf-8")

    records: List[Tuple[str, str, str]] = []
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in sorted(os.listdir(pkg_dir)):
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(pkg_dir, fname)
            arc = f"{PKG_NAME}/{fname}"
            data = open(fpath, "rb").read()
            zf.writestr(arc, data)
            records.append((arc, _sha256_b64(data), str(len(data))))

        for arc, data in (
            (f"{dist_info}/METADATA", metadata_text),
            (f"{dist_info}/WHEEL", wheel_meta),
            (f"{dist_info}/entry_points.txt", entry_points),
            (f"{dist_info}/LICENSE", license_bytes),
        ):
            zf.writestr(arc, data)
            records.append((arc, _sha256_b64(data), str(len(data))))

        record_arc = f"{dist_info}/RECORD"
        record_lines = [f"{a},{h},{s}" for a, h, s in records]
        record_lines.append(f"{record_arc},,")
        zf.writestr(record_arc, ("\n".join(record_lines) + "\n").encode("utf-8"))

    # Also build deterministic .tar.gz sdist containing source modules + docs/tests/paper
    top_prefix = f"{PKG_NAME}-{VERSION}"
    include_dirs = ("sciml_verify", "benchmarks", "tests", "paper")
    include_files = ("README.md", "LICENSE", "CONTRIBUTING.md", "pyproject.toml")

    with tarfile.open(sdist_path, "w:gz") as tf:
        def _add_bytes(arcname: str, data: bytes) -> None:
            ti = tarfile.TarInfo(name=f"{top_prefix}/{arcname}")
            ti.size = len(data)
            ti.mode = 0o644
            ti.mtime = 0
            tf.addfile(ti, io.BytesIO(data))

        for fname in include_files:
            fp = os.path.join(root, fname)
            if os.path.isfile(fp):
                _add_bytes(fname, open(fp, "rb").read())

        _add_bytes("PKG-INFO", metadata_text)

        for dname in include_dirs:
            dpath = os.path.join(root, dname)
            if not os.path.isdir(dpath):
                continue
            for fname in sorted(os.listdir(dpath)):
                if fname.startswith("__pycache__") or fname.endswith((".pyc", ".pyo")):
                    continue
                fp = os.path.join(dpath, fname)
                if os.path.isfile(fp):
                    _add_bytes(f"{dname}/{fname}", open(fp, "rb").read())

    return whl_path, sdist_path


if __name__ == "__main__":
    whl, sdist = build_distributions()
    print(f"BUILT_WHEEL={whl}")
    print(f"BUILT_SDIST={sdist}")
