# Kaggle dev verification for the TITAN AlgoPerf submission

This folder builds the private Kaggle kernels used to rerun the AlgoPerf
development workloads for the review in
[`furqan-y-khan/TITAN`](https://github.com/furqan-y-khan/TITAN) (issues #9 and
#10).  The kernels clone the pinned benchmark
`mlcommons/algorithmic-efficiency@58491177c1a0cfcf75f6b2331c512a7d6facd842`,
apply the two upstream fixes documented below, install the TITAN submission and
run `submission_runner.py`.

A Kaggle kernel push uploads only the single `code_file` named in
`kernel-metadata.json`, so `build_kernel.py` embeds the submission snapshot and
the patch strings into the generated `run.py`.  The embedded SHA256 digests are
recorded in `build_manifest.json` and in the logs; the verified bytes are the
tracked files in `algoperf_submission/`.

## Files

| File | Purpose |
|---|---|
| `bench_patches.py` | Single source of truth for the pinned benchmark SHA and the two upstream fixes. |
| `build_kernel.py` | Generates a self-contained `run.py` + `kernel-metadata.json`; can regenerate the committed `.patch` files and assert they match upstream. |
| `run_template.py` | Kernel template. Modes: `checks` (CPU integration gate), `mnist`, `cifar`. |
| `verify_criteo_routing.py` | Criteo1TB-style DLRM routing check (raw `embedding_chunk_*` parameters and output head on the AdamW branch, decoupled `matrix_lr`, one real optimizer step). |

## Upstream benchmark defects

1. `algoperf/workloads/mnist/workload.py::_normalize` casts TFDS `uint8`
   pixels to float but never divides by 255, so the workload feeds roughly
   `[-0.42, 827]` into the 784 -> 128 -> 10 sigmoid MLP.  The MNIST development
   target (validation accuracy 0.97) is unreachable in 60 s for the upstream
   development algorithm (0.9584) and for TITAN (0.9611).
   Fix: `algoperf_submission/patches/mnist_input_scaling.patch`.
2. `algoperf/workloads/cifar/cifar_pytorch/workload.py` calls
   `data_utils.dataloader_iterator_wrapper` (removed; the helper is
   `PrefetchedWrapper`) and in the wrong order relative to `data_utils.cycle`
   (which converts `(inputs, targets)` tuples into dicts).  The CIFAR dev
   workload crashes while building the training queue.
   Fix: `algoperf_submission/patches/cifar_prefetched_wrapper.patch`.

Both patches were re-generated against the pinned upstream SHA and verified to
apply with `git apply --check -p1` (see `build_kernel.py --write-patches`).

## Build, push, poll, download

```powershell
# 1. Build a staged kernel (run.py + kernel-metadata.json)
python kaggle/algoperf_dev/build_kernel.py --mode checks --out build/algoperf_dev/checks
python kaggle/algoperf_dev/build_kernel.py --mode mnist  --out build/algoperf_dev/mnist
python kaggle/algoperf_dev/build_kernel.py --mode cifar  --out build/algoperf_dev/cifar

# 2. Push (the CLI account owns the kernel; the ids are furkaan309/*)
$env:KAGGLE_API_TOKEN = "<kaggle API token>"
python -m kaggle kernels push -p build/algoperf_dev/checks -t 21600

# 3. Poll
python -m kaggle kernels status furkaan309/titan-algoperf-checks

# 4. Download only the artifacts (logs/ and experiments/ are the only outputs)
python -m kaggle kernels output furkaan309/titan-algoperf-checks `
  -p build/kaggle_out/checks -o --file-pattern "^logs/|^experiments/"
```

The kernels write the clone, datasets and tools under `/tmp/titan_algoperf`
(override with `SCRATCH_ROOT`), so only `logs/` and `experiments/` are persisted
in the Kaggle output.

## Mode behaviour

- `checks` (CPU): `submission_checker.py`, import smoke test, MNIST data warmup,
  a 2-step MNIST run and the Criteo routing check.
- `mnist` (GPU): 5 trials on the pristine harness, 5 trials with the MNIST
  input-scaling patch, then a fixed-configuration `matrix_lr` sweep
  (`3e-3`, `1e-2`, `3e-2`) on the pristine harness to test the review's
  learning-rate hypothesis.
- `cifar` (GPU): unpatched crash repro, a 20-step loader smoke test with the
  pipeline patch, a 5-configuration screening at the cosine horizon
  (`--max_global_steps=5000`), then an official-budget confirmation of the
  winning configuration using an explicit list-form search space.

All trials use `--torch_compile=False --save_checkpoints=False`, a fixed
`--rng_seed`, and one visible GPU (`CUDA_VISIBLE_DEVICES=0`) to keep the runs
comparable and free of `DataParallel` wrapper edge cases.  If a phase fails the
kernel still writes `logs/errors.txt` and `logs/DONE.json` and exits 0 so the
evidence can be downloaded.

## Local fallback

The generated script only uses Kaggle paths by default.  To reproduce on a local
machine, set `WORK_ROOT` and `SCRATCH_ROOT` and run the generated `run.py` with a
Python 3.11+ environment that has the benchmark's PyTorch dependencies.
