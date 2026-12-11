# Upstream AlgoPerf benchmark defects found during the issue #9 verification

The development-workload evidence in [`dev_verification.log`](dev_verification.log)
is produced against `mlcommons/algorithmic-efficiency` at
`58491177c1a0cfcf75f6b2331c512a7d6facd842` (the "latest" benchmark version in the
leaderboard README).  Two defects in that commit make the `mnist` and `cifar`
development workloads unusable for an optimizer that is not allowed to change
the data pipeline.  Both are fixed by one-line patches committed under
[`patches/`](patches/); only the benchmark is patched, never the submission.

## 1. MNIST inputs are never scaled to `[0, 1]`

`algoperf/workloads/mnist/workload.py:20-21`:

```python
def _normalize(image: spec.Tensor, mean: float, stddev: float) -> spec.Tensor:
  return (tf.cast(image, tf.float32) - mean) / stddev
```

TFDS returns `uint8` images in `[0, 255]`, so the workload feeds roughly
`[-0.42, 827]` into the 784 -> 128 -> 10 sigmoid MLP instead of the intended
`[-0.42, 2.82]`.  The workload target is 0.97 validation accuracy with a 60 s
budget, and no optimizer reaches it:

- `algorithms/development_algorithms/mnist/mnist_pytorch` (the benchmark's own
  development algorithm) plateaus at **0.9584** validation / 0.9598 test;
- the TITAN submission plateaus at **0.9611** / 0.9637 on the same host and at
  **0.9498** over five sampled configs in the Kaggle rerun (fewer steps fit in
  the budget on a T4);
- a fixed-configuration `matrix_lr` sweep at `3e-3`, `1e-2` and `3e-2` on the
  pristine benchmark gives **0.9560 / 0.9470 / 0.9351** — larger matrix steps
  make it worse, so the reviewer's learning-rate hypothesis is not the binding
  constraint.

Fix ([`patches/mnist_input_scaling.patch`](patches/mnist_input_scaling.patch)):

```diff
-  return (tf.cast(image, tf.float32) - mean) / stddev
+  return (tf.cast(image, tf.float32) / 255.0 - mean) / stddev
```

With this line the same five sampled configs reach
**0.9681 / 0.9711 / 0.9720 / 0.9714 / 0.9544** inside the 60 s budget — three of
five above target, best 0.9720 at step 1108 and 39.1 s of submission time
([`dev_verification.log`](dev_verification.log) section 5).

## 2. The CIFAR PyTorch input pipeline cannot start

`algoperf/workloads/cifar/cifar_pytorch/workload.py:117-118`:

```python
    dataloader = data_utils.cycle(dataloader, custom_sampler=USE_PYTORCH_DDP)
    dataloader = data_utils.dataloader_iterator_wrapper(dataloader, DEVICE)
```

- `algoperf.data_utils` has no `dataloader_iterator_wrapper`; the prefetch
  helper is `PrefetchedWrapper` (renamed in the PyTorch input-pipeline cleanup).
- The two lines are in the wrong order: `data_utils.cycle` converts the
  dataloader's `(inputs, targets)` tuples into the `{'inputs': ..., 'targets':
  ...}` dicts that `data_selection` consumes, so the prefetch wrapper has to run
  first.  The ImageNet PyTorch workload shows the correct order.

The development workload therefore aborts while building the training queue:

```
File "algoperf/workloads/cifar/cifar_pytorch/workload.py", line 118, in _build_dataset
    dataloader = data_utils.dataloader_iterator_wrapper(dataloader, DEVICE)
AttributeError: module 'algoperf.data_utils' has no attribute 'dataloader_iterator_wrapper'
```

Fix ([`patches/cifar_prefetched_wrapper.patch`](patches/cifar_prefetched_wrapper.patch)):

```diff
-    dataloader = data_utils.cycle(dataloader, custom_sampler=USE_PYTORCH_DDP)
-    dataloader = data_utils.dataloader_iterator_wrapper(dataloader, DEVICE)
+    dataloader = data_utils.PrefetchedWrapper(dataloader, DEVICE)
+    dataloader = data_utils.cycle(dataloader, custom_sampler=USE_PYTORCH_DDP)
```

With this fix the CIFAR workload starts.  In
[`dev_verification.log`](dev_verification.log) the screening configuration
reaches 0.8930 validation, and the official-budget confirmation reaches 0.8920
validation / 0.8835 test at the first periodic evaluation (602.6 s of the
3600 s budget).

## Reproducing the two defects

```bash
git clone https://github.com/mlcommons/algorithmic-efficiency.git
cd algorithmic-efficiency
git checkout 58491177c1a0cfcf75f6b2331c512a7d6facd842
pip install -e . --no-deps          # plus tensorflow, tensorflow-datasets, jax
python - <<'PY'
import tensorflow_datasets as tfds
print(tfds.load('mnist', split='train').element_spec['image'].dtype)  # uint8
PY
python algorithms/submission_checker.py <submission_root>
python submission_runner.py --framework=pytorch --workload=cifar \
  --tuning_ruleset=external --num_tuning_trials=1 \
  --submission_path=<submission>.py \
  --tuning_search_space=<search_space>.json \
  --experiment_dir=/tmp/algoperf --experiment_name=cifar_repro
```

## Environment note (not a benchmark defect per se)

On Kaggle's `torch 2.11.0+cu130` / `CUDA 13.0` T4 image, `submission_runner.py`
aborts with `Fatal Python error: Floating-point exception` when it starts the
**second** tuning trial in the same process.  The abort happens inside
`train_once` -> `_reset_cuda_mem` -> `torch._C._cuda_clearCublasWorkspaces()`.
The verification therefore runs one tuning configuration per process
([`kaggle/algoperf_dev`](../kaggle/algoperf_dev)); the official evaluator's
environment is not affected by this workaround.

Upstream report: [mlcommons/algorithmic-efficiency#933](https://github.com/mlcommons/algorithmic-efficiency/issues/933); fix PR [#934](https://github.com/mlcommons/algorithmic-efficiency/pull/934).
