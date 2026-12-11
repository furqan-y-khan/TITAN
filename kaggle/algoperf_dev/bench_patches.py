"""Upstream AlgoPerf benchmark defects pinned for the TITAN dev verification.

Both defects exist in `mlcommons/algorithmic-efficiency` at commit
58491177c1a0cfcf75f6b2331c512a7d6facd842 (the "latest" benchmark version
referenced by the leaderboard).  They are unrelated to the TITAN submission:

1. `algoperf/workloads/mnist/workload.py::_normalize` casts the TFDS `uint8`
   image to float but never scales it to [0, 1], so the workload feeds inputs
   in roughly [-0.42, 827] into the 784 -> 128 -> 10 sigmoid MLP.  The MNIST
   development target (validation accuracy 0.97) is unreachable in the 60 s
   budget for any optimizer: the upstream development algorithm reaches 0.9584
   and TITAN 0.9611.

2. `algoperf/workloads/cifar/cifar_pytorch/workload.py` calls
   `data_utils.dataloader_iterator_wrapper`, which no longer exists (the helper
   was renamed `PrefetchedWrapper`), and in the wrong order relative to
   `data_utils.cycle` (which converts the `(inputs, targets)` tuples into the
   dicts the runner expects).  The ImageNet PyTorch workload shows the correct
   order.  Without the fix the CIFAR dev workload crashes while building the
   training queue.

This module is the single source of truth for the two fixes: the Kaggle kernel
builder embeds these strings and applies them with strict "exactly once"
assertions, and `build_kernel.py --write-patches` regenerates the `.patch` files
committed under `algoperf_submission/patches/`.
"""

BENCH_REPO = "https://github.com/mlcommons/algorithmic-efficiency.git"
BENCH_SHA = "58491177c1a0cfcf75f6b2331c512a7d6facd842"

MNIST_PATH = "algoperf/workloads/mnist/workload.py"
MNIST_OLD = "  return (tf.cast(image, tf.float32) - mean) / stddev\n"
MNIST_NEW = "  return (tf.cast(image, tf.float32) / 255.0 - mean) / stddev\n"

CIFAR_PATH = "algoperf/workloads/cifar/cifar_pytorch/workload.py"
CIFAR_OLD = (
    "    dataloader = data_utils.cycle(dataloader, custom_sampler=USE_PYTORCH_DDP)\n"
    "    dataloader = data_utils.dataloader_iterator_wrapper(dataloader, DEVICE)\n"
)
CIFAR_NEW = (
    "    dataloader = data_utils.PrefetchedWrapper(dataloader, DEVICE)\n"
    "    dataloader = data_utils.cycle(dataloader, custom_sampler=USE_PYTORCH_DDP)\n"
)

PATCHES = {
    "mnist": {
        "title": "Scale TFDS MNIST uint8 pixels to [0, 1] before normalization",
        "path": MNIST_PATH,
        "old": MNIST_OLD,
        "new": MNIST_NEW,
    },
    "cifar": {
        "title": "Restore the CIFAR PyTorch input pipeline (PrefetchedWrapper)",
        "path": CIFAR_PATH,
        "old": CIFAR_OLD,
        "new": CIFAR_NEW,
    },
}

PATCH_FILE_NAMES = {
    "mnist": "mnist_input_scaling.patch",
    "cifar": "cifar_prefetched_wrapper.patch",
}
