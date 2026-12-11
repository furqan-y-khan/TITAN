"""Build a self-contained Kaggle kernel for the TITAN AlgoPerf verification.

A Kaggle kernel push uploads only the single ``code_file`` named in
``kernel-metadata.json``, so the submission snapshot, the upstream patches and
the Criteo routing checker are embedded (gzip+base64) into the generated
``run.py``.  This script is deterministic: the embedded bytes are the tracked
files, and every digest is recorded in ``build_manifest.json``.

Examples
--------
    python kaggle/algoperf_dev/build_kernel.py --mode checks --out build/checks
    python kaggle/algoperf_dev/build_kernel.py --mode mnist  --out build/mnist
    python kaggle/algoperf_dev/build_kernel.py --mode cifar  --out build/cifar

Push the result with:

    python -m kaggle kernels push -p build/<mode> -t 28800
"""

from __future__ import annotations

import argparse
import base64
import difflib
import gzip
import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from bench_patches import (
    BENCH_REPO,
    BENCH_SHA,
    PATCHES,
    PATCH_FILE_NAMES,
)

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
SUBMISSION_DIR = REPO_ROOT / "algoperf_submission"
TEMPLATE_PATH = THIS_DIR / "run_template.py"
CRITEO_CHECKER_PATH = THIS_DIR / "verify_criteo_routing.py"
PATCH_DIR = SUBMISSION_DIR / "patches"

SUBMISSION_FILE_NAMES = (
    "__init__.py",
    "submission.py",
    "titan_optimizer.py",
    "tuning_search_space.json",
    "requirements.txt",
    "submission_info.yml",
)

KERNELS = {
    "checks": {
        "id": "furkaan309/titan-algoperf-checks",
        "title": "TITAN AlgoPerf checks",
        "enable_gpu": False,
        "session_timeout": 10800,
    },
    "mnist": {
        "id": "furkaan309/titan-algoperf-mnist-dev",
        "title": "TITAN AlgoPerf mnist dev",
        "enable_gpu": True,
        "session_timeout": 21600,
    },
    "cifar": {
        "id": "furkaan309/titan-algoperf-cifar-dev",
        "title": "TITAN AlgoPerf cifar dev",
        "enable_gpu": True,
        "session_timeout": 28800,
    },
}


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _blob(data: bytes) -> str:
    return base64.b64encode(gzip.compress(data)).decode("ascii")


def collect_submission_files() -> tuple[dict, dict]:
    blobs = {}
    hashes = {}
    for name in SUBMISSION_FILE_NAMES:
        path = SUBMISSION_DIR / name
        if not path.is_file():
            continue
        data = path.read_bytes()
        blobs[name] = _blob(data)
        hashes[name] = _sha256(data)
    missing = {"submission.py", "titan_optimizer.py", "tuning_search_space.json"} - set(
        blobs
    )
    if missing:
        raise SystemExit(f"missing required submission files: {sorted(missing)}")
    return blobs, hashes


def write_patch_files() -> list:
    PATCH_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for key, info in PATCHES.items():
        try:
            url = (
                "https://raw.githubusercontent.com/mlcommons/"
                f"algorithmic-efficiency/{BENCH_SHA}/{info['path']}"
            )
            with urllib.request.urlopen(url, timeout=60) as response:
                original = response.read().decode("utf-8")
            if original.count(info["old"]) != 1:
                raise RuntimeError("patch site not unique in upstream source")
            patched = original.replace(info["old"], info["new"])
            old_lines = original.splitlines(keepends=True)
            new_lines = patched.splitlines(keepends=True)
        except Exception as error:  # noqa: BLE001
            print(f"warning: could not fetch {info['path']} ({error}); "
                  "writing a snippet diff instead")
            old_lines = info["old"].splitlines(keepends=True)
            new_lines = info["new"].splitlines(keepends=True)
        diff = "".join(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile="a/" + info["path"],
                tofile="b/" + info["path"],
                n=3,
            )
        )
        header = (
            f"# {info['title']}\n"
            f"# Upstream: {BENCH_REPO} @ {BENCH_SHA}\n"
            f"# Apply from the repository root: `git apply -p1 "
            f"algoperf_submission/patches/{PATCH_FILE_NAMES[key]}`.\n"
        )
        path = PATCH_DIR / PATCH_FILE_NAMES[key]
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(header + diff)
        written.append(str(path))
    return written


def check_upstream() -> None:
    """Assert each patch matches exactly once in the pinned upstream files."""
    print(f"checking patches against {BENCH_SHA}")
    for key, info in PATCHES.items():
        url = (
            f"https://raw.githubusercontent.com/mlcommons/algorithmic-efficiency/"
            f"{BENCH_SHA}/{info['path']}"
        )
        with urllib.request.urlopen(url, timeout=60) as response:
            text = response.read().decode("utf-8")
        count = text.count(info["old"])
        if count != 1:
            raise SystemExit(
                f"patch '{key}' matched {count} times in {info['path']} (expected 1)"
            )
        print(f"  {key}: ok ({info['path']})")


def build(mode: str, out_dir: Path, titan_sha: str | None) -> dict:
    if mode not in KERNELS:
        raise SystemExit(f"unknown mode: {mode}")
    titan_sha = titan_sha or _git_sha()

    blobs, hashes = collect_submission_files()
    extra_blobs = {"verify_criteo_routing.py": _blob(CRITEO_CHECKER_PATH.read_bytes())}
    extra_hashes = {
        "verify_criteo_routing.py": _sha256(CRITEO_CHECKER_PATH.read_bytes())
    }

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    replacements = {
        "__MODE__": mode,
        "__TITAN_SHA__": titan_sha,
        "__BENCH_SHA__": BENCH_SHA,
        "__BENCH_REPO__": BENCH_REPO,
        "__SUBMISSION_FILES__": json.dumps(blobs, sort_keys=True),
        "__SUBMISSION_HASHES__": json.dumps(hashes, sort_keys=True),
        "__PATCHES__": json.dumps(PATCHES, sort_keys=True),
        "__EXTRA_FILES__": json.dumps(extra_blobs, sort_keys=True),
    }
    source = template
    for token, value in replacements.items():
        source = source.replace(token, value)

    leftover = sorted(set(re.findall(r"__[A-Z][A-Z0-9_]*__", source)))
    if leftover:
        raise SystemExit(f"unsubstituted template tokens: {leftover}")
    compile(source, "run.py", "exec")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "run.py", "w", encoding="utf-8", newline="\n") as handle:
        handle.write(source)

    kernel = KERNELS[mode]
    metadata = {
        "id": kernel["id"],
        "title": kernel["title"],
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": kernel["enable_gpu"],
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(out_dir / "kernel-metadata.json", "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(metadata, indent=2) + "\n")

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "kernel_id": kernel["id"],
        "session_timeout": kernel["session_timeout"],
        "titan_sha": titan_sha,
        "benchmark_sha": BENCH_SHA,
        "benchmark_repo": BENCH_REPO,
        "submission_sha256": hashes,
        "extra_sha256": extra_hashes,
        "patch_sha256": {
            key: _sha256(json.dumps(info, sort_keys=True).encode("utf-8"))
            for key, info in PATCHES.items()
        },
        "run_py_sha256": _sha256(source.encode("utf-8")),
    }
    with open(out_dir / "build_manifest.json", "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=sorted(KERNELS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha", default=None, help="override the TITAN commit SHA")
    parser.add_argument(
        "--write-patches",
        action="store_true",
        help="regenerate algoperf_submission/patches/*.patch",
    )
    parser.add_argument(
        "--check-upstream",
        action="store_true",
        help="verify each patch matches the pinned upstream source",
    )
    args = parser.parse_args()

    if args.write_patches:
        for path in write_patch_files():
            print(f"wrote {path}")
    if args.check_upstream:
        check_upstream()

    manifest = build(args.mode, args.out, args.sha)
    print(json.dumps(manifest, indent=2))
    print(f"\nkernel staged at: {args.out}")
    print(f"push with: python -m kaggle kernels push -p {args.out} -t {manifest['session_timeout']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
