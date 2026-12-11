"""Generated Kaggle kernel runner for the TITAN AlgoPerf dev verification.

This file is a template.  `kaggle/algoperf_dev/build_kernel.py` replaces the
``{{TOKEN}}`` placeholders with the embedded submission snapshot, the upstream
patch strings and the commit hashes, then pushes the result as a private Kaggle
kernel.  Nothing here depends on the host filesystem: the kernel clones the
pinned benchmark, installs the missing dependencies, applies the upstream
patches, and runs the AlgoPerf `submission_runner.py`.

Modes
-----
``checks``  CPU only: submission_checker, import smoke test, a 2-step MNIST run
            and the Criteo1TB-style parameter-routing verification.
``mnist``   GPU: 5 unpatched trials, 5 trials with the MNIST input-scaling fix,
            then a fixed-configuration matrix-LR sweep on the unpatched harness.
``cifar``   GPU: unpatched crash repro, a 20-step loader smoke test with the
            CIFAR pipeline fix, a 5-config screening at the schedule horizon,
            then an official-budget confirmation of the winning configuration.

All artifacts are written under ``$WORK_ROOT/logs`` (default
``/kaggle/working``) and the script exits 0 even if a phase fails, so the
outputs can always be downloaded with ``kaggle kernels output``.
"""

from __future__ import annotations

import ast
import base64
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

MODE = "__MODE__"
TITAN_SHA = "__TITAN_SHA__"
BENCH_SHA = "__BENCH_SHA__"
BENCH_REPO = "__BENCH_REPO__"
SUBMISSION_FILES = __SUBMISSION_FILES__
SUBMISSION_HASHES = __SUBMISSION_HASHES__
PATCHES = __PATCHES__
EXTRA_FILES = __EXTRA_FILES__

RNG_SEED = 20261211
TARGETS = {"mnist": 0.97, "cifar": 0.85}
MNIST_BUDGET_LOG = "mnist"
CIFAR_BUDGET_LOG = "cifar"

WORK = os.environ.get("WORK_ROOT", "/kaggle/working")
SCRATCH = os.environ.get("SCRATCH_ROOT", "/tmp/titan_algoperf")
LOGS = os.path.join(WORK, "logs")
EXPERIMENTS = os.path.join(WORK, "experiments")
BENCH = os.path.join(SCRATCH, "algoperf")
DATA = os.path.join(SCRATCH, "data")
SEARCH_SPACES = os.path.join(SCRATCH, "search_spaces")
TOOLS = os.path.join(SCRATCH, "tools")
PKG = os.path.join(SCRATCH, "submission_pkg")
SUBMISSION_REL = "submissions/external_tuning/titan"
SUBMISSION_SEARCH_SPACE_REL = f"{SUBMISSION_REL}/tuning_search_space.json"

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
if MODE != "checks":
    # Keep the harness single-device: the submission's batch sizes are tuned for
    # one accelerator and DataParallel only adds wrapper edge cases.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------
def _read(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _write(path: str, text: str, mode: str = "a") -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, mode, encoding="utf-8") as f:
        f.write(text)
        f.flush()


def log(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}"
    print(line, flush=True)
    _write(os.path.join(LOGS, "run.log"), line + "\n")


def section(title: str) -> None:
    log("=" * 78)
    log(title)
    log("=" * 78)


def run(
    cmd,
    log_path: str,
    cwd: str | None = None,
    timeout: int | None = None,
    extra_env: dict | None = None,
):
    """Run a subprocess, tee its output to `log_path`, and return the code."""
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    printable = " ".join(cmd)
    log("$ " + printable)
    started = time.time()
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(f"$ {printable}\n")
        handle.flush()
        process = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        try:
            output, _ = process.communicate(timeout=timeout)
            return_code = process.returncode
        except subprocess.TimeoutExpired:
            process.kill()
            output, _ = process.communicate()
            return_code = "TIMEOUT"
        handle.write(output or "")
        handle.flush()
    tail = (output or "").splitlines()[-40:]
    for line in tail:
        print(line, flush=True)
    log(f"exit={return_code} elapsed={time.time() - started:.1f}s")
    return return_code


# ---------------------------------------------------------------------------
# Environment / dependencies
# ---------------------------------------------------------------------------
PROBE_SCRIPT = r"""
import importlib, json
names = [
    "tensorflow", "tensorflow_datasets", "jax", "absl", "clu", "GPUtil",
    "psutil", "pandas", "numpy", "torch", "torchvision", "tensorboard",
]
versions = {}
for name in names:
    try:
        module = importlib.import_module(name)
        versions[name] = getattr(module, "__version__", "unknown")
    except Exception:
        versions[name] = None
print("PROBE_JSON=" + json.dumps(versions))
"""


def probe_modules() -> dict:
    probe_log = os.path.join(LOGS, "probe.log")
    run([sys.executable, "-c", PROBE_SCRIPT], probe_log, timeout=600)
    match = re.search(r"PROBE_JSON=(\{.*\})", _read(probe_log))
    if not match:
        return {}
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return {}


def install_environment() -> None:
    section("Installing dependencies")
    versions = probe_modules()
    log("preinstalled versions: " + json.dumps(versions, sort_keys=True))

    py313 = sys.version_info >= (3, 13)
    installs = []
    if versions.get("tensorflow") is None:
        # TensorFlow 2.19 has no cp313 wheels; the Kaggle image's Python is
        # 3.13, so fall back to the latest compatible release there.
        installs.append("tensorflow-cpu" if py313 else "tensorflow-cpu==2.19.0")
        if not py313:
            installs.append("numpy==2.0.2")
    if versions.get("tensorflow_datasets") is None:
        installs.append(
            "tensorflow-datasets" if py313 else "tensorflow-datasets==4.9.9"
        )
    if versions.get("jax") is None:
        installs.append("jax")
    if versions.get("absl") is None:
        installs.append("absl-py==2.1.0")
    if versions.get("clu") is None:
        installs.append("clu==0.0.12")
    if versions.get("GPUtil") is None:
        installs.append("gputil==1.4.0")
    if versions.get("psutil") is None:
        installs.append("psutil==6.1.0")
    if versions.get("tensorboard") is None:
        installs.append("tensorboard")
    if versions.get("pandas") is None:
        installs.append("pandas")

    pip_log = os.path.join(LOGS, "pip_install.log")
    pip_flags = ["--quiet", "--disable-pip-version-check"]
    if installs:
        log("installing: " + " ".join(installs))
        code = run(
            [sys.executable, "-m", "pip", "install", *pip_flags, *installs],
            pip_log,
            timeout=3000,
        )
        if code != 0:
            log("site-packages install failed; retrying with --user")
            run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--user",
                    *pip_flags,
                    *installs,
                ],
                pip_log,
                timeout=3000,
            )

    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-e",
            BENCH,
            "--no-deps",
            *pip_flags,
        ],
        pip_log,
        timeout=900,
    )

    smoke_code = (
        "import algoperf, tensorflow, torch, jax, tensorflow_datasets;"
        "print('IMPORTS_OK', tensorflow.__version__, torch.__version__,"
        " jax.__version__, tensorflow_datasets.__version__)"
    )
    smoke_log = os.path.join(LOGS, "import_smoke.log")
    code = run([sys.executable, "-c", smoke_code], smoke_log, timeout=600)
    if code != 0:
        log("import smoke failed; installing the full pinned environment")
        full = [
            "numpy",
            "tensorflow-cpu",
            "tensorflow-datasets",
            "jax",
            "absl-py==2.1.0",
            "clu==0.0.12",
            "gputil==1.4.0",
            "psutil==6.1.0",
            "tensorboard",
            "pandas",
        ]
        run(
            [sys.executable, "-m", "pip", "install", *pip_flags, *full],
            pip_log,
            timeout=3600,
        )
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-e",
                BENCH,
                "--no-deps",
                *pip_flags,
            ],
            pip_log,
            timeout=900,
        )
        run([sys.executable, "-c", smoke_code], smoke_log, timeout=600)
    log("dependency installation finished")


# ---------------------------------------------------------------------------
# Benchmark checkout and patches
# ---------------------------------------------------------------------------
def clone_benchmark() -> None:
    section("Cloning the pinned AlgoPerf benchmark")
    if os.path.isfile(os.path.join(BENCH, "submission_runner.py")):
        log("benchmark already present")
    else:
        os.makedirs(BENCH, exist_ok=True)
        run(["git", "init", "-q", BENCH], os.path.join(LOGS, "git.log"), timeout=300)
        run(
            ["git", "-C", BENCH, "remote", "add", "origin", BENCH_REPO],
            os.path.join(LOGS, "git.log"),
            timeout=300,
        )
        code = run(
            ["git", "-C", BENCH, "fetch", "--depth", "1", "origin", BENCH_SHA],
            os.path.join(LOGS, "git.log"),
            timeout=900,
        )
        if code != 0:
            log("fetch by SHA failed; falling back to a shallow clone")
            shutil.rmtree(BENCH, ignore_errors=True)
            run(
                ["git", "clone", "--quiet", BENCH_REPO, BENCH],
                os.path.join(LOGS, "git.log"),
                timeout=1800,
            )
            run(
                ["git", "-C", BENCH, "fetch", "--depth", "50", "origin", BENCH_SHA],
                os.path.join(LOGS, "git.log"),
                timeout=900,
            )
        run(
            ["git", "-C", BENCH, "checkout", "-q", "FETCH_HEAD"],
            os.path.join(LOGS, "git.log"),
            timeout=300,
        )
    head = subprocess.check_output(
        ["git", "-C", BENCH, "rev-parse", "HEAD"], text=True
    ).strip()
    log(f"benchmark HEAD={head}")
    if not head.startswith(BENCH_SHA[:12]):
        log(f"WARNING: expected benchmark commit {BENCH_SHA}, got {head}")


def save_pristine() -> None:
    for info in PATCHES.values():
        path = os.path.join(BENCH, info["path"])
        if not os.path.isfile(path):
            raise RuntimeError(f"patch target not found: {path}")
        shutil.copyfile(path, path + ".orig")
        log(f"pristine copy: {info['path']}")


def apply_patch(key: str) -> None:
    info = PATCHES[key]
    path = os.path.join(BENCH, info["path"])
    text = _read(path)
    occurrences = text.count(info["old"])
    if occurrences != 1:
        raise RuntimeError(
            f"patch '{key}': expected exactly one match in {info['path']}, "
            f"found {occurrences}"
        )
    _write(path, text.replace(info["old"], info["new"]), mode="w")
    log(f"applied patch: {key} ({info['path']})")


def restore_patch(key: str) -> None:
    info = PATCHES[key]
    path = os.path.join(BENCH, info["path"])
    shutil.copyfile(path + ".orig", path)
    log(f"restored pristine: {key}")


# ---------------------------------------------------------------------------
# Submission materialization
# ---------------------------------------------------------------------------
def write_blobs(root: str, blobs: dict, expected_hashes: dict | None = None) -> None:
    for name, payload in blobs.items():
        raw = gzip.decompress(base64.b64decode(payload))
        digest = hashlib.sha256(raw).hexdigest()
        expected = (expected_hashes or {}).get(name)
        if expected and digest != expected:
            raise RuntimeError(f"hash mismatch for {name}: {digest} != {expected}")
        path = os.path.join(root, name)
        os.makedirs(os.path.dirname(path) or root, exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(raw)
        log(f"materialized {name} sha256={digest}")


def materialize_submission() -> None:
    section("Materializing the TITAN submission")
    target = os.path.join(BENCH, SUBMISSION_REL)
    write_blobs(target, SUBMISSION_FILES, SUBMISSION_HASHES)
    write_blobs(TOOLS, EXTRA_FILES)
    shutil.rmtree(PKG, ignore_errors=True)
    write_blobs(
        os.path.join(PKG, "external_tuning", "titan"),
        SUBMISSION_FILES,
        SUBMISSION_HASHES,
    )


# ---------------------------------------------------------------------------
# Harness commands
# ---------------------------------------------------------------------------
def runner_command(
    workload: str,
    trials: int,
    search_space: str,
    experiment_name: str,
    extra: tuple = (),
):
    return [
        sys.executable,
        "submission_runner.py",
        "--framework=pytorch",
        f"--workload={workload}",
        "--tuning_ruleset=external",
        f"--experiment_dir={EXPERIMENTS}",
        f"--experiment_name={experiment_name}",
        f"--submission_path={SUBMISSION_REL}/submission.py",
        f"--tuning_search_space={search_space}",
        f"--num_tuning_trials={trials}",
        "--torch_compile=False",
        "--save_checkpoints=False",
        f"--data_dir={DATA}",
        f"--rng_seed={RNG_SEED}",
        *extra,
    ]


def parse_trials(log_path: str) -> list:
    text = _read(log_path)
    trials = []
    for hyperparameters_match in re.finditer(
        r"Hyperparameters: Hyperparameters\(([^\n]*)\)", text
    ):
        inner = hyperparameters_match.group(1)
        try:
            hparams = eval(  # noqa: S307
                "dict(" + inner + ")",
                {"__builtins__": {}, "dict": dict},
            )
        except Exception:
            hparams = {"raw": inner}
        metrics_match = re.search(
            r"Metrics: (\{[^\n]*\})\n", text[hyperparameters_match.end() :]
        )
        if not metrics_match:
            continue
        offset = hyperparameters_match.end() + metrics_match.start()
        try:
            metrics = ast.literal_eval(metrics_match.group(1))
        except Exception:
            continue
        timing_match = re.search(r"Timing: ([^\n]+)", text[offset:])
        timing = timing_match.group(1).strip() if timing_match else None
        evaluations = metrics.get("eval_results") or []
        best = None
        for step, result in evaluations:
            value = result.get("validation/accuracy")
            if value is None:
                continue
            if best is None or value > best["validation"]:
                best = {
                    "step": step,
                    "validation": value,
                    "test": result.get("test/accuracy"),
                    "submission_time": result.get("accumulated_submission_time"),
                    "total_duration": result.get("total_duration"),
                }
        trials.append(
            {
                "trial": len(trials) + 1,
                "hparams": hparams,
                "best": best,
                "timing": timing,
                "num_evals": len(evaluations),
            }
        )
    return trials


def summarize(label: str, target: float, trials: list) -> str:
    lines = [f"### {label} (validation target {target})"]
    if not trials:
        lines.append("no completed tuning trials were parsed")
    for trial in trials:
        best = trial.get("best") or {}
        lines.append(
            "trial {trial}: validation={val} test={test} step={step} "
            "submission_time={time} reached={reached}".format(
                trial=trial["trial"],
                val=_fmt(best.get("validation")),
                test=_fmt(best.get("test")),
                step=best.get("step"),
                time=_fmt(best.get("submission_time")),
                reached=bool(
                    best.get("validation") is not None
                    and best["validation"] > target
                ),
            )
        )
        lines.append("  hparams: " + json.dumps(trial["hparams"], sort_keys=True))
    reached = any(
        trial.get("best") and trial["best"].get("validation", 0) > target
        for trial in trials
    )
    lines.append(f"result: {'TARGET REACHED' if reached else 'target NOT reached'}")
    return "\n".join(lines)


def _fmt(value) -> str:
    if value is None:
        return "None"
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return str(value)


def run_and_parse(
    label: str,
    workload: str,
    command,
    timeout: int,
):
    log_path = os.path.join(LOGS, f"{label}.log")
    code = run(command, log_path, cwd=BENCH, timeout=timeout)
    trials = parse_trials(log_path)
    target = TARGETS[workload]
    summary = summarize(label, target, trials)
    log(summary)
    _write(os.path.join(LOGS, "summary.txt"), summary + "\n\n")
    with open(os.path.join(LOGS, f"{label}.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "label": label,
                "workload": workload,
                "target": target,
                "exit_code": code,
                "trials": trials,
            },
            handle,
            indent=2,
        )
    return code, trials


def generate_halton_configs(count: int) -> list:
    """Sample `count` external-tuning configs with the benchmark's own sampler."""
    search_space_abs = os.path.join(BENCH, SUBMISSION_SEARCH_SPACE_REL)
    code = (
        "import json\n"
        "from algoperf import halton\n"
        f"space = json.load(open({search_space_abs!r}))\n"
        f"configs = halton.generate_search(space, {count})\n"
        "print('HALTON_JSON=' + json.dumps([c._asdict() for c in configs]))\n"
    )
    log_path = os.path.join(LOGS, f"halton_{count}.log")
    run([sys.executable, "-c", code], log_path, cwd=BENCH, timeout=600)
    match = re.search(r"HALTON_JSON=(\[.*\])", _read(log_path))
    if not match:
        raise RuntimeError("failed to generate Halton configs")
    configs = json.loads(match.group(1))
    _write(
        os.path.join(LOGS, f"halton_{count}.json"),
        json.dumps(configs, indent=2) + "\n",
        mode="w",
    )
    paths = []
    for index, config in enumerate(configs):
        path = os.path.join(SEARCH_SPACES, f"halton{count}_{index:02d}.json")
        write_list_search_space(path, [config])
        paths.append(path)
    log("Halton configs: " + json.dumps(configs, sort_keys=True))
    return paths


def run_config_sequence(
    label: str,
    workload: str,
    config_paths: list,
    extra: tuple = (),
    timeout: int = 900,
) -> list:
    """Run one tuning trial per subprocess and aggregate the parsed trials."""
    target = TARGETS[workload]
    combined = []
    for index, config_path in enumerate(config_paths):
        name = f"{label}_{index + 1:02d}"
        log_path = os.path.join(LOGS, f"{name}.log")
        code = run(
            runner_command(workload, 1, config_path, name, extra),
            log_path,
            cwd=BENCH,
            timeout=timeout,
        )
        for trial in parse_trials(log_path):
            trial["trial"] = len(combined) + 1
            trial["config_file"] = os.path.basename(config_path)
            trial["exit_code"] = code
            combined.append(trial)
    summary = summarize(label, target, combined)
    log(summary)
    _write(os.path.join(LOGS, "summary.txt"), summary + "\n\n")
    with open(
        os.path.join(LOGS, f"{label}.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "label": label,
                "workload": workload,
                "target": target,
                "trials": combined,
            },
            handle,
            indent=2,
        )
    return combined


def write_list_search_space(path: str, configs: list) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(configs, handle, indent=2)
    log(f"wrote search space {path}: {json.dumps(configs, sort_keys=True)}")


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
def run_submission_checker() -> None:
    section("submission_checker.py")
    checker_log = os.path.join(LOGS, "submission_checker.log")
    run(
        [
            sys.executable,
            "algorithms/submission_checker.py",
            PKG,
            "--log_output",
            checker_log,
        ],
        os.path.join(LOGS, "submission_checker.stdout.log"),
        cwd=BENCH,
        timeout=900,
    )


def prepare_mnist_data() -> None:
    section("Preparing MNIST data")
    code = (
        "import tensorflow_datasets as tfds\n"
        f"root = {DATA!r}\n"
        "for split in ('train[:50000]', 'train[50000:]', 'test'):\n"
        "    ds = tfds.load('mnist', split=split, data_dir=root, shuffle_files=False)\n"
        "    next(iter(ds.batch(1024)))\n"
        "print('MNIST_OK')\n"
    )
    run(
        [sys.executable, "-c", code],
        os.path.join(LOGS, "mnist_data.log"),
        cwd=BENCH,
        timeout=1800,
    )


def do_checks() -> None:
    prepare_mnist_data()
    run_submission_checker()

    section("Import smoke test")
    run(
        [
            sys.executable,
            "-c",
            "import algoperf, tensorflow, torch, jax, tensorflow_datasets;"
            "print('IMPORTS_OK', tensorflow.__version__, torch.__version__,"
            " jax.__version__, tensorflow_datasets.__version__)",
        ],
        os.path.join(LOGS, "import_smoke.log"),
        cwd=BENCH,
        timeout=600,
    )

    section("MNIST 2-step integration run (CPU)")
    run_and_parse(
        "checks_mnist_2step",
        "mnist",
        runner_command(
            "mnist",
            1,
            SUBMISSION_SEARCH_SPACE_REL,
            "checks_mnist_2step",
            ("--max_global_steps=2",),
        ),
        timeout=1800,
    )

    section("Criteo1TB-style parameter routing check")
    run(
        [sys.executable, os.path.join(TOOLS, "verify_criteo_routing.py")],
        os.path.join(LOGS, "criteo_routing.log"),
        cwd=BENCH,
        timeout=900,
        extra_env={"TITAN_SUBMISSION_DIR": os.path.join(BENCH, SUBMISSION_REL)},
    )


def do_mnist() -> None:
    prepare_mnist_data()
    configs = generate_halton_configs(5)

    # The upstream submission_runner clears the CUDA workspace at the start of
    # every tuning trial and crashes with SIGFPE on the second call in this
    # Kaggle image.  One process per config sidesteps the runner bug while
    # still evaluating the exact configs the external tuning ruleset samples.
    section("MNIST pristine harness (5 sampled configs, one process each)")
    run_config_sequence("mnist_unpatched", "mnist", configs, timeout=600)

    section("MNIST with input-scaling patch (same 5 configs)")
    apply_patch("mnist")
    try:
        run_config_sequence("mnist_patched", "mnist", configs, timeout=600)
    finally:
        restore_patch("mnist")

    section("MNIST matrix-LR sweep on the pristine harness")
    sweep_paths = []
    for matrix_lr in (3e-3, 1e-2, 3e-2):
        config = {
            "learning_rate": 1e-3,
            "matrix_lr": matrix_lr,
            "one_minus_beta1": 0.1,
            "beta2": 0.99,
            "weight_decay": 1e-4,
            "warmup_factor": 0.05,
            "ns_steps": 5,
            "conv_mode": False,
            "label_smoothing": 0.0,
            "dropout_rate": 0.0,
        }
        path = os.path.join(SEARCH_SPACES, f"mnist_sweep_{matrix_lr:g}.json")
        write_list_search_space(path, [config])
        sweep_paths.append(path)
    run_config_sequence(
        "mnist_matrix_lr_sweep", "mnist", sweep_paths, timeout=600
    )


def prepare_cifar_data() -> None:
    section("Preparing CIFAR-10 data")
    code = (
        "import torchvision;"
        f"torchvision.datasets.CIFAR10(root={DATA!r}, train=True, download=True);"
        f"torchvision.datasets.CIFAR10(root={DATA!r}, train=False, download=True);"
        "print('CIFAR_OK')"
    )
    run(
        [sys.executable, "-c", code],
        os.path.join(LOGS, "cifar_data.log"),
        cwd=BENCH,
        timeout=2400,
    )


def do_cifar() -> None:
    prepare_cifar_data()

    section("CIFAR unpatched harness (expected AttributeError)")
    run(
        runner_command(
            "cifar",
            1,
            SUBMISSION_SEARCH_SPACE_REL,
            "cifar_unpatched",
            ("--max_global_steps=20",),
        ),
        os.path.join(LOGS, "cifar_unpatched.log"),
        cwd=BENCH,
        timeout=1800,
    )

    section("CIFAR loader smoke test with the pipeline patch")
    apply_patch("cifar")
    run(
        runner_command(
            "cifar",
            1,
            SUBMISSION_SEARCH_SPACE_REL,
            "cifar_patched_smoke",
            ("--max_global_steps=20", "--skip_evals"),
        ),
        os.path.join(LOGS, "cifar_patched_smoke.log"),
        cwd=BENCH,
        timeout=1800,
    )

    section("CIFAR screening at the cosine horizon (5 sampled configs)")
    configs = generate_halton_configs(5)
    trials = run_config_sequence(
        "cifar_screening",
        "cifar",
        configs,
        extra=("--max_global_steps=5000",),
        timeout=2400,
    )
    target = TARGETS["cifar"]
    winners = [
        trial
        for trial in trials
        if trial.get("best")
        and trial["best"].get("validation") is not None
        and trial["best"]["validation"] > target
    ]
    if not winners:
        log("no screening configuration reached the CIFAR target")
        return
    winner = max(winners, key=lambda trial: trial["best"]["validation"])
    log(
        "winning screening config: val={val} step={step} hparams={hp}".format(
            val=_fmt(winner["best"]["validation"]),
            step=winner["best"].get("step"),
            hp=json.dumps(winner["hparams"], sort_keys=True),
        )
    )

    section("CIFAR official-budget confirmation of the winning config")
    confirmation_path = os.path.join(SEARCH_SPACES, "cifar_confirmed.json")
    write_list_search_space(confirmation_path, [winner["hparams"]])
    run_and_parse(
        "cifar_official",
        "cifar",
        runner_command(
            "cifar", 1, confirmation_path, "cifar_official_confirmation"
        ),
        timeout=7200,
    )


# ---------------------------------------------------------------------------
# Environment report / main
# ---------------------------------------------------------------------------
def write_environment_report() -> None:
    section("Environment report")
    lines = [
        f"mode: {MODE}",
        f"titan_sha: {TITAN_SHA}",
        f"benchmark_sha: {BENCH_SHA}",
        f"work_root: {WORK}",
        f"submission_sha256: {json.dumps(SUBMISSION_HASHES, sort_keys=True)}",
        "",
    ]
    for command in (
        ["uname", "-a"],
        ["nproc"],
        ["free", "-h"],
        ["df", "-h", WORK],
        ["nvidia-smi"],
        [sys.executable, "-V"],
    ):
        try:
            output = subprocess.check_output(
                command, text=True, stderr=subprocess.STDOUT, timeout=120
            )
        except Exception as error:  # noqa: BLE001
            output = f"<failed: {error}>"
        lines.append("$ " + " ".join(command))
        lines.append(output.rstrip())
        lines.append("")
    report = "\n".join(lines)
    _write(os.path.join(LOGS, "environment.txt"), report + "\n", mode="w")
    log(report)


def main() -> int:
    started = time.time()
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(EXPERIMENTS, exist_ok=True)
    os.makedirs(SEARCH_SPACES, exist_ok=True)
    section(f"TITAN AlgoPerf dev verification (mode={MODE})")
    log(f"TITAN_SHA={TITAN_SHA}")
    log(f"BENCH_SHA={BENCH_SHA}")
    log("submission hashes: " + json.dumps(SUBMISSION_HASHES, sort_keys=True))
    status = "ok"
    try:
        write_environment_report()
        clone_benchmark()
        save_pristine()
        install_environment()
        materialize_submission()
        if MODE == "checks":
            do_checks()
        elif MODE == "mnist":
            do_mnist()
        elif MODE == "cifar":
            do_cifar()
        else:
            raise RuntimeError(f"unknown mode: {MODE}")
    except Exception:  # noqa: BLE001
        status = "failed"
        traceback_text = traceback.format_exc()
        log("PHASE FAILED:\n" + traceback_text)
        _write(os.path.join(LOGS, "errors.txt"), traceback_text + "\n")
    finally:
        done = {
            "mode": MODE,
            "status": status,
            "titan_sha": TITAN_SHA,
            "benchmark_sha": BENCH_SHA,
            "elapsed_sec": round(time.time() - started, 1),
            "summary": _read(os.path.join(LOGS, "summary.txt")),
        }
        with open(os.path.join(LOGS, "DONE.json"), "w", encoding="utf-8") as handle:
            json.dump(done, handle, indent=2)
        log("DONE " + json.dumps({k: done[k] for k in ("mode", "status", "elapsed_sec")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
