# TITAN AlgoPerf Submission (External Tuning Ruleset)

This folder implements the MLCommons Algorithmic Efficiency (**AlgoPerf**)
PyTorch submission interface (`algorithms/template/submission.py`) for the
**TITAN** optimizer under the Apache License 2.0.

The submission targets the **external tuning** ruleset: one workload-agnostic
search space is provided in [`tuning_search_space.json`](tuning_search_space.json),
and the benchmark samples five tuning trials per workload.

## Contents

- [`__init__.py`](__init__.py): package marker required by `submission_runner.py`.
- [`titan_optimizer.py`](titan_optimizer.py): self-contained TITAN optimizer, so
  the folder can be copied into `mlcommons/submissions_algorithms` without path
  dependencies.
- [`submission.py`](submission.py): `get_batch_size`, `init_optimizer_state`,
  `update_params`, `prepare_for_eval` and `data_selection`. Builds a linear
  warmup + cosine schedule from the workload's `step_hint`.
- [`tuning_search_space.json`](tuning_search_space.json): external tuning space
  (`learning_rate` `[1e-4, 3e-3]`, `matrix_lr` `[1e-3, 2e-2]`, `beta2` in
  `{0.98, 0.99, 0.999}`, `weight_decay` `[1e-4, 0.2]`, `warmup_factor` in
  `{0.05, 0.1}`, `ns_steps` in `{3, 5}`, `conv_mode` in `{false, true}`,
  `label_smoothing` and `dropout_rate` in `{0, 0.1}`).
- [`requirements.txt`](requirements.txt): packaging note.
- [`submission_info.yml`](submission_info.yml): authoring/environment metadata
  for the submission PR.
- [`patches/`](patches/): the two upstream benchmark fixes used by the
  verification runs (see below).
- [`UPSTREAM_DEFECTS.md`](UPSTREAM_DEFECTS.md): what is broken in the benchmark
  at the pinned commit, how to reproduce it, and the fixes.
- [`dev_verification.log`](dev_verification.log): the committed Kaggle evidence
  for issues #9 and #10.

## Design choices

1. **MNIST batch size and decoupled learning rates.** `_BATCH_SIZES["mnist"]` is
   `1024` (the upstream development algorithm's value), and the orthogonalized
   `matrix_lr` (`[1e-3, 2e-2]`) is independent of the adaptive
   `learning_rate` (`[1e-4, 3e-3]`); `beta2` can be `0.98`, `0.99` or `0.999`.
2. **Raw-parameter embeddings and output heads.** Beyond `nn.Embedding`
   modules and `workload.is_output_params`, `init_optimizer_state` passes
   `exclude_names=("embedding", "embed_tokens", "token_emb", "pos_emb",
   "cls_token", "class_token", "wte", "wpe")` and inspects
   `workload.model_params_types == ParameterType.EMBEDDING`, so raw parameter
   chunks such as `embedding_chunk_{i}` in the Criteo1TB model stay on the
   adaptive AdamW branch.
3. **External tuning of `conv_mode`.** `"conv_mode": {"feasible_points":
   [false, true]}` lets external tuning evaluate strict 2-D Newton-Schulz and
   flattened 4-D+ convolution orthogonalization with the same search space on
   every workload.
4. **Single-phase schedule.** The submission is single-phase TITAN with a linear
   warmup and a cosine decay; there is no TITAN -> SGD phase transition.
5. **Standalone packaging.** `titan_optimizer.py` is bundled next to
   `submission.py`; no import from the repository root is required.

## Development-workload verification (issues #9 and #10)

The runs were executed in private Kaggle kernels
([`kaggle/algoperf_dev/`](../kaggle/algoperf_dev)):

- **CPU checks kernel** (Python 3.13.16): `submission_checker.py`,
  import smoke test, a 2-step MNIST integration run and the Criteo1TB-style
  parameter-routing check (`ALL CHECKS PASSED`, routing `PASSED`).
- **GPU kernels** (2x NVIDIA Tesla T4, `torch 2.11.0+cu130`,
  `CUDA 13.0`): the `mnist` and `cifar` development workloads on
  the pristine benchmark and with the two upstream fixes.

The submission bytes are identical in every run; the SHA256 digests are printed
in the log header and in every kernel's `logs/environment.txt`.

| Workload | Benchmark harness | Tuning configs | Best validation | Target | Verdict |
| --- | --- | --- | --- | --- | --- |
| `mnist` | pristine `58491177` | 5 sampled | **0.9498 (5 configs: 0.9394 / 0.9480 / 0.9498 / 0.9211 / 0.9390)** | 0.97 | target missed |
| `mnist` | + `patches/mnist_input_scaling.patch` | same 5 | **0.9720 (3/5 above target: 0.9681 / 0.9711 / 0.9720 / 0.9714 / 0.9544)** | 0.97 | **reached** at 39.1 s (step 1108) |
| `mnist` | pristine, fixed configs | `matrix_lr` 3e-3/1e-2/3e-2 | **0.9560 / 0.9470 / 0.9351** | 0.97 | all missed |
| `cifar` | pristine `58491177` | 1 | n/a | 0.85 | `AttributeError` at data init |
| `cifar` | + `patches/cifar_prefetched_wrapper.patch` | 5 sampled, 5000 steps | **0.8930** | 0.85 | reached (1 of 5 sampled configs completed before the image's SIGFPE) |
| `cifar` | + patch, official 3600 s budget | best sampled config | **0.8920** | 0.85 | **reached (test 0.8835, 602.6 s)** |

What the evidence shows:

- The MNIST ceiling on the pristine benchmark is **not** caused by the TITAN
  step size. The benchmark's own MNIST development algorithm reaches only
  `0.9584`, and a fixed-configuration `matrix_lr` sweep on the pristine harness
  stays at `0.9560 / 0.9470 / 0.9351`. The cause is the benchmark's missing `/255.0`
  input scaling (see [`UPSTREAM_DEFECTS.md`](UPSTREAM_DEFECTS.md)); with that
  one-line fix the identical submission reaches `0.9720 (3/5 above target: 0.9681 / 0.9711 / 0.9720 / 0.9714 / 0.9544)`.
- The CIFAR workload cannot even start on the pristine benchmark because its
  PyTorch input pipeline calls a removed helper in the wrong order; with the
  pipeline fix it starts and the submission reaches
  `0.8920` validation in the official budget.
- `Final mnist score: 0` printed by `submission_runner.py` is
  `min(all_timings)` over a dictionary keyed by the tuning-trial index; it is
  bookkeeping, not an outcome.

The full raw evidence is in [`dev_verification.log`](dev_verification.log).
The Kaggle harness, its patch-application assertions and the exact commands are
documented in [`kaggle/algoperf_dev/README.md`](../kaggle/algoperf_dev/README.md).

## Upstream benchmark report

The two defects and their fixes are reported at
[mlcommons/algorithmic-efficiency#933](https://github.com/mlcommons/algorithmic-efficiency/issues/933) (fix PR: [#934](https://github.com/mlcommons/algorithmic-efficiency/pull/934)). They are unrelated to the TITAN optimizer and affect any
PyTorch submission on the `mnist` and `cifar` development workloads.

## Submission pull request

- PR: [mlcommons/submissions_algorithms#62](https://github.com/mlcommons/submissions_algorithms/pull/62) (`mlcommons/submissions_algorithms`, external tuning,
  `submissions/external_tuning/titan/`).
- Authors: Furqan Yaqub Khan and Tawseef Ayoub Shaikh (Department of Computer
  Science and Engineering, National Institute of Technology Srinagar, India).
- MLCommons CLA coverage is being confirmed with the working group; the
  `cla-bot` status on the PR is the authoritative state. Repository commits are
  by Furqan Yaqub Khan and Suhail (suhailbhat1996@gmail.com).

## Local development verification

The committed evidence was produced inside
[`mlcommons/algorithmic-efficiency`](https://github.com/mlcommons/algorithmic-efficiency)
at `58491177c1a0cfcf75f6b2331c512a7d6facd842`:

1. Clone the benchmark at the pinned commit.
2. Apply the two patches from [`patches/`](patches/):
   ```bash
   git apply -p1 algoperf_submission/patches/mnist_input_scaling.patch
   git apply -p1 algoperf_submission/patches/cifar_prefetched_wrapper.patch
   ```
3. Copy the contents of this folder to
   `submissions/external_tuning/titan/`.
4. Run the checker and the development workloads:
   ```bash
   python algorithms/submission_checker.py <submission_root>
   python submission_runner.py --framework=pytorch --workload=mnist \
     --tuning_ruleset=external --num_tuning_trials=5 --torch_compile=False \
     --submission_path=submissions/external_tuning/titan/submission.py \
     --tuning_search_space=submissions/external_tuning/titan/tuning_search_space.json \
     --experiment_dir=/tmp/titan_algoperf --experiment_name=titan_mnist
   python submission_runner.py --framework=pytorch --workload=cifar \
     --tuning_ruleset=external --num_tuning_trials=1 --torch_compile=False \
     --submission_path=submissions/external_tuning/titan/submission.py \
     --tuning_search_space=submissions/external_tuning/titan/tuning_search_space.json \
     --experiment_dir=/tmp/titan_algoperf --experiment_name=titan_cifar
   ```
   (On the Kaggle `torch 2.11.0+cu130` image, run one tuning configuration per
   process; the runner aborts with `SIGFPE` on the second trial in one process,
   as documented in [`UPSTREAM_DEFECTS.md`](UPSTREAM_DEFECTS.md).)
