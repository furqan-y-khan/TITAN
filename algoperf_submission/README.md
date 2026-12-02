# TITAN AlgoPerf Submission (External Tuning Ruleset)

This self-contained folder implements the MLCommons Algorithmic Efficiency (**AlgoPerf**) PyTorch submission interface (`algorithms/template/submission.py`) for the **TITAN** optimizer under **Apache License 2.0**.

## Contents
- `__init__.py`: Package marker required by `submission_runner.py`.
- `titan_optimizer.py`: Self-contained copy of the canonical `TITAN` optimizer so the submission directory can be copied directly into `mlcommons/submissions_algorithms/external_tuning/titan/` without external path dependencies.
- `submission.py`: Defines `get_batch_size`, `init_optimizer_state`, `update_params`, `prepare_for_eval`, and `data_selection` using single-phase `TITAN` (supporting independent `matrix_lr` and adaptive `learning_rate`) plus a warning-free `LambdaLR` linear warmup + cosine decay schedule.
- `tuning_search_space.json`: Workload-agnostic external tuning search space applied identically across all AlgoPerf workloads (`learning_rate` in `[1e-4, 3e-3]`, `matrix_lr` in `[1e-3, 2e-2]`, `beta2` in `[0.98, 0.99, 0.999]`, `weight_decay` in `[1e-4, 0.2]`, `ns_steps` in `[3, 5]`, `conv_mode` in `[false, true]`).
- `requirements.txt`: Dependency declaration for AlgoPerf submission packaging.
- `dev_verification.log`: Measured output from running `algorithms/submission_checker.py`, 3 external-tuning trials of `submission_runner.py` on `mnist` (`--torch_compile=False`, reaching `0.9611` validation / `0.9637` test, compared against upstream `development_algorithms/mnist/mnist_pytorch/submission.py` at `0.9584` validation / `0.9598` test under the same unscaled `[0, 255]` TFDS `MnistWorkload` input pipeline and 60s budget), `--workload=cifar` (`AttributeError` in upstream `algoperf/workloads/cifar/cifar_pytorch/workload.py:118` plus direct `CifarWorkload` ResNet-18 `TITAN` step checks), and Criteo1TB `embedding_chunk_{i}` / output-head parameter-routing + decoupled `matrix_lr` verification.

## Design Choices & Issue #9 Findings
1. **MNIST Batch Size (`1024`) & Decoupled Matrix vs. Adaptive Learning Rates:** Previously `_BATCH_SIZES["mnist"] = 16` capped 60s `submission_runner.py` runs to ~3.7 epochs while `step_hint = 7813` decayed LR to zero at ~2.5 epochs (`0.9164` best validation accuracy). Setting `_BATCH_SIZES["mnist"] = 1024` (matching upstream `algorithms/development_algorithms/mnist/mnist_pytorch/submission.py`), decoupling `matrix_lr` (`[1e-3, 2e-2]`) from adaptive `learning_rate` (`[1e-4, 3e-3]`), and allowing `beta2` in `[0.98, 0.99, 0.999]` raises 3-trial `mnist` validation accuracy to `0.9611` (`0.9637` test). Neither `TITAN` nor upstream's own `mnist_pytorch` dev baseline (`0.9584`) reaches `0.97` in 60s on unmodified `mlcommons/algorithmic-efficiency@5849117` because `algoperf/workloads/mnist/workload.py:20-21` omits `/ 255.0` before subtracting `0.1307`, feeding `[-0.424, 827.229]` inputs into a `Sigmoid` MLP (on standard `[0, 1]`-scaled MNIST, `TITAN` reaches `0.9800`).
2. **Criteo & Raw-Parameter Embeddings:** Beyond `nn.Embedding` modules and `workload.is_output_params`, `init_optimizer_state` passes `exclude_names=("embedding", "embed_tokens", "token_emb", "pos_emb", "cls_token", "class_token", "wte", "wpe")` and checks `workload.model_params_types == ParameterType.EMBEDDING` so raw parameter chunks (such as `embedding_chunk_{i}` in `criteo1tb_pytorch/models.py`) and token/class embeddings stay on the adaptive AdamW branch (`learning_rate`) instead of Newton–Schulz orthogonalization (`matrix_lr`).
3. **External Tuning of `conv_mode`:** `"conv_mode": {"feasible_points": [false, true]}` is included in `tuning_search_space.json` so external tuning evaluates both strict-2D Newton–Schulz (`false`) and flattened 4D+ convolution orthogonalization (`true`) without workload-specific overrides.
4. **Single-Phase Schedule (No SGD Phase):** Any two-phase TITAN→SGD transition discussed on the MLCommons mailing list has been intentionally dropped; `submission.py` runs single-phase `TITAN` with linear warmup + cosine LR decay throughout training.
5. **Standalone Packaging:** `titan_optimizer.py` is bundled inside `algoperf_submission/` alongside `submission.py`, `__init__.py`, `tuning_search_space.json`, and `requirements.txt`.

## Local Development Workload Verification
To test locally inside [`mlcommons/algorithmic-efficiency`](https://github.com/mlcommons/algorithmic-efficiency) on `mnist` and `cifar`:
1. Copy the contents of `algoperf_submission/` (`__init__.py`, `titan_optimizer.py`, `submission.py`, `tuning_search_space.json`, `requirements.txt`) into `external_tuning/titan/` (or `submissions/titan/` inside `algorithmic-efficiency`).
2. Run the AlgoPerf submission structure checker and runner on the `mnist` and `cifar` development workloads:
   ```bash
   python3 algorithms/submission_checker.py path/to/submission_root
   python3 submission_runner.py \
     --framework=pytorch \
     --workload=mnist \
     --tuning_ruleset=external \
     --experiment_dir=/tmp/titan_algoperf_dev \
     --experiment_name=titan_mnist_dev \
     --submission_path=submissions/titan/submission.py \
     --tuning_search_space=submissions/titan/tuning_search_space.json \
     --num_tuning_trials=1
   python3 submission_runner.py \
     --framework=pytorch \
     --workload=cifar \
     --tuning_ruleset=external \
     --experiment_dir=/tmp/titan_algoperf_dev \
     --experiment_name=titan_cifar_dev \
     --submission_path=submissions/titan/submission.py \
     --tuning_search_space=submissions/titan/tuning_search_space.json \
     --num_tuning_trials=1
   ```
   *(On Windows hosts without Triton support for `torch.compile`, pass `--torch_compile=False`.)*
