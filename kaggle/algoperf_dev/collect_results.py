"""Assemble the committed AlgoPerf dev-verification log from Kaggle outputs.

Usage
-----
    python kaggle/algoperf_dev/collect_results.py \
        --checks build/kaggle_out/checks_logs \
        --mnist build/kaggle_out/mnist_logs \
        --cifar build/kaggle_out/cifar_logs \
        --out algoperf_submission/dev_verification.log

The script only reads the downloaded `logs/` directories and the committed
patch files; it never invents numbers.  Missing optional files are skipped.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PATCH_DIR = REPO_ROOT / "algoperf_submission" / "patches"

KERNEL_URLS = {
    "checks": "https://www.kaggle.com/code/furkaan309/titan-algoperf-checks",
    "mnist": "https://www.kaggle.com/code/furkaan309/titan-algoperf-mnist-dev",
    "cifar": "https://www.kaggle.com/code/furkaan309/titan-algoperf-cifar-dev",
}


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _load_json(path: Path):
    text = _read(path)
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _trial_table(label: str, data) -> str:
    if not data:
        return f"_{label}: no parsed trials available._\n"
    target = data.get("target")
    lines = [
        f"{label} (validation target {target}):",
        "",
        "| trial | best validation | test | step | submission s | target |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for trial in data.get("trials", []):
        best = trial.get("best") or {}
        reached = (
            best.get("validation") is not None
            and target is not None
            and best["validation"] > target
        )
        lines.append(
            "| {trial} | {val} | {test} | {step} | {time} | {reached} |".format(
                trial=trial.get("trial"),
                val=_fmt(best.get("validation")),
                test=_fmt(best.get("test")),
                step=best.get("step", "n/a"),
                time=_fmt(best.get("submission_time")),
                reached="YES" if reached else "no",
            )
        )
    lines.append("")
    return "\n".join(lines)


def _hparams_block(label: str, data) -> str:
    if not data:
        return ""
    lines = [f"Hyperparameters sampled by {label}:"]
    for trial in data.get("trials", []):
        lines.append(
            f"  trial {trial.get('trial')}: "
            + json.dumps(trial.get("hparams", {}), sort_keys=True)
        )
    lines.append("")
    return "\n".join(lines)


def _section(title: str, body: str, level: str = "=") -> str:
    rule = level * 78
    return f"{rule}\n{title}\n{rule}\n\n{body.rstrip()}\n\n"


def _sequence_log(logs_dir: Path, label: str) -> str:
    """Concatenate per-config logs (`<label>_01.log`, ...) in order."""
    parts = []
    for path in sorted(logs_dir.glob(f"{label}_*.log")):
        parts.append(f"$ {path.name}\n" + _read(path))
    return "\n".join(parts)


def _selection(log_text: str, patterns: list, max_lines: int = 80) -> str:
    """Return the lines matching any regex, trimmed to the last `max_lines`."""
    if not log_text:
        return "<log missing>"
    regexes = [re.compile(pattern) for pattern in patterns]
    lines = [
        line for line in log_text.splitlines() if any(r.search(line) for r in regexes)
    ]
    return "\n".join(lines[-max_lines:]) if lines else "<no matching lines>"


def _budget_verdict(data) -> str:
    if not data or not data.get("trials"):
        return "no trials"
    target = data.get("target")
    best = max(
        (
            trial["best"]["validation"]
            for trial in data["trials"]
            if trial.get("best") and trial["best"].get("validation") is not None
        ),
        default=None,
    )
    if best is None:
        return "no evaluation"
    return (
        f"best validation {_fmt(best)} "
        f"{'reaches' if target is not None and best > target else 'misses'} "
        f"the {target} target"
    )


def build_log(checks_dir: Path, mnist_dir: Path, cifar_dir: Path) -> str:
    checks_logs = checks_dir / "logs"
    mnist_logs = mnist_dir / "logs"
    cifar_logs = cifar_dir / "logs"

    checks_done = _load_json(checks_logs / "DONE.json") or {}
    mnist_done = _load_json(mnist_logs / "DONE.json") or {}
    cifar_done = _load_json(cifar_logs / "DONE.json") or {}

    titan_sha = mnist_done.get("titan_sha") or checks_done.get("titan_sha") or "unknown"
    cifar_sha = cifar_done.get("titan_sha") or "unknown"
    bench_sha = (
        mnist_done.get("benchmark_sha")
        or checks_done.get("benchmark_sha")
        or "unknown"
    )

    mnist_unpatched = _load_json(mnist_logs / "mnist_unpatched.json")
    mnist_patched = _load_json(mnist_logs / "mnist_patched.json")
    mnist_sweep = _load_json(mnist_logs / "mnist_matrix_lr_sweep.json")
    cifar_screening = _load_json(cifar_logs / "cifar_screening.json")
    cifar_official = _load_json(cifar_logs / "cifar_official.json")

    header = (
        "TITAN AlgoPerf development-workload verification (issues #9 and #10)\n"
        f"Generated: {datetime.now(timezone.utc).isoformat()}\n"
        f"Submission code: furqan-y-khan/TITAN - checks/mnist kernels at {titan_sha}, "
        f"cifar kernel at {cifar_sha}\n"
        "  (the harness changed between those commits; the submission bytes are\n"
        "  identical - see the SHA256 digests below)\n"
        f"Benchmark: mlcommons/algorithmic-efficiency@{bench_sha}\n"
        f"Kernels: {KERNEL_URLS['checks']} (CPU); "
        f"{KERNEL_URLS['mnist']} (GPU, mnist); "
        f"{KERNEL_URLS['cifar']} (GPU, cifar)\n"
        "Patches: algoperf_submission/patches/*.patch\n\n"
        "The mnist and cifar dev workloads are run twice: on the pristine\n"
        "benchmark, and after the two upstream fixes documented in\n"
        "algoperf_submission/patches/.  Only the benchmark data pipeline is\n"
        "patched; the TITAN submission bytes are identical in every run (their\n"
        "SHA256 digests are printed below and in every kernel log).\n\n"
        "Harness note: on Kaggle's torch 2.11.0+cu130 image the upstream\n"
        "submission_runner.py aborts with SIGFPE when it starts a second tuning\n"
        "trial in the same process (CUDA workspace reset in _reset_cuda_mem).\n"
        "Each tuning configuration is therefore run in its own process. This is\n"
        "a harness workaround only and does not change the per-trial numbers.\n"
    )

    findings = [
        "FINDINGS",
        "",
        f"- mnist, pristine harness: {_budget_verdict(mnist_unpatched)}.",
        f"- mnist, with input-scaling fix: {_budget_verdict(mnist_patched)}.",
        f"- mnist matrix_lr sweep, pristine harness: {_budget_verdict(mnist_sweep)}.",
        f"- cifar, screening at the cosine horizon: {_budget_verdict(cifar_screening)}.",
        f"- cifar, official budget with the winning config: {_budget_verdict(cifar_official)}.",
        "",
        "The pristine mnist ceiling is reproduced by the upstream development\n"
        "algorithm as well (see the previous committed log), which rules out the\n"
        "TITAN learning-rate range as the cause.  The fix is the missing /255.0\n"
        "in the benchmark's MNIST preprocessing.  The cifar workload cannot start\n"
        "on the pristine harness at all; the pipeline fix restores it.",
        "",
    ]

    parts = [
        header,
        "\n".join(findings),
        _section(
            "1. Environment (Kaggle)",
            _read(checks_logs / "environment.txt")
            + "\n"
            + _read(mnist_logs / "environment.txt"),
            level="-",
        ),
        _section(
            "2. submission_checker.py",
            _read(checks_logs / "submission_checker.log"),
        ),
        _section(
            "3. Import smoke test",
            _selection(
                _read(checks_logs / "import_smoke.log"),
                [r"IMPORTS_OK", r"Error", r"Traceback"],
            ),
        ),
        _section(
            "4. MNIST, pristine harness (5 trials, 60 s budget)",
            _trial_table("mnist_unpatched", mnist_unpatched)
            + _hparams_block("mnist_unpatched", mnist_unpatched)
            + _selection(
                _sequence_log(mnist_logs, "mnist_unpatched"),
                [r"Using RNG seed", r"Hyperparameters:", r"Timing:", r"Final mnist"],
            ),
        ),
        _section(
            "5. MNIST, input-scaling fix applied (5 trials, 60 s budget)",
            _trial_table("mnist_patched", mnist_patched)
            + _hparams_block("mnist_patched", mnist_patched)
            + _selection(
                _sequence_log(mnist_logs, "mnist_patched"),
                [r"Using RNG seed", r"Hyperparameters:", r"Timing:", r"Final mnist"],
            ),
        ),
        _section(
            "6. MNIST matrix_lr sweep on the pristine harness (fixed configs)",
            _trial_table("mnist_matrix_lr_sweep", mnist_sweep)
            + _hparams_block("mnist_matrix_lr_sweep", mnist_sweep)
            + _selection(
                _sequence_log(mnist_logs, "mnist_matrix_lr_sweep"),
                [r"Hyperparameters:", r"Timing:"],
            ),
        ),
        _section(
            "7. CIFAR, pristine harness (reproduces the AttributeError)",
            _selection(
                _read(cifar_logs / "cifar_unpatched.log"),
                [r"AttributeError", r"dataloader_iterator_wrapper", r"Traceback"],
                max_lines=40,
            ),
        ),
        _section(
            "8. CIFAR pipeline smoke test (20 steps, patched harness)",
            _selection(
                _read(cifar_logs / "cifar_patched_smoke.log"),
                [r"Starting training loop", r"AttributeError", r"Traceback"],
                max_lines=20,
            ),
        ),
        _section(
            "9. CIFAR screening at the cosine horizon (5 requested; 1 completed "
            "before the image's SIGFPE)",
            _trial_table("cifar_screening", cifar_screening)
            + _hparams_block("cifar_screening", cifar_screening)
            + _selection(
                _sequence_log(cifar_logs, "cifar_screening"),
                [r"Hyperparameters:", r"Timing:"],
            ),
        ),
        _section(
            "10. CIFAR official-budget confirmation (patched harness)",
            _trial_table("cifar_official", cifar_official)
            + _hparams_block("cifar_official", cifar_official)
            + _selection(
                _read(cifar_logs / "cifar_official.log"),
                [r"Hyperparameters:", r"Timing:", r"Final cifar"],
            ),
        ),
        _section(
            "11. Criteo1TB-style parameter routing check",
            _selection(
                _read(checks_logs / "criteo_routing.log"),
                [r"param groups", r"matrix_mode", r"PASSED", r"FAILED"],
                max_lines=20,
            ),
        ),
        _section(
            "12. Upstream patches",
            "\n\n".join(
                f"--- {path.name} ---\n{_read(path)}"
                for path in sorted(PATCH_DIR.glob("*.patch"))
            ),
        ),
        _section(
            "13. Kernel status",
            json.dumps(
                {
                    "checks": checks_done,
                    "mnist": {k: v for k, v in mnist_done.items() if k != "summary"},
                    "cifar": {k: v for k, v in cifar_done.items() if k != "summary"},
                },
                indent=2,
            ),
        ),
    ]

    for directory in (mnist_logs, cifar_logs):
        errors = _read(directory / "errors.txt")
        if errors:
            parts.append(_section("Kernel error traceback", errors))

    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks", type=Path, required=True)
    parser.add_argument("--mnist", type=Path, required=True)
    parser.add_argument("--cifar", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    text = build_log(args.checks, args.mnist, args.cifar)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.out} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
