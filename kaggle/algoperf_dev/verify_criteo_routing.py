"""Verify TITAN parameter routing on a Criteo1TB-style DLRM model.

The AlgoPerf Criteo model stores its embedding table as raw ``nn.Parameter``
chunks (``embedding_chunk_{i}``), not as ``nn.Embedding`` modules, and exposes
its output projection through the workload's ``is_output_params`` hook.  This
check builds a small DLRM-shaped model with those properties and asserts:

* every ``embedding_chunk_*`` parameter lands on the adaptive AdamW branch;
* the workload-declared output parameters land on the adaptive AdamW branch;
* hidden matrices land on the Newton-Schulz branch;
* the two branches receive the decoupled ``learning_rate`` / ``matrix_lr``;
* one optimizer step updates every parameter without NaNs.

Exit code 0 on success, 1 on failure.
"""

from __future__ import annotations

import math
import os
import sys
import warnings

import torch

warnings.filterwarnings("ignore", message="Detected call of")


def main() -> int:
    submission_dir = os.environ.get("TITAN_SUBMISSION_DIR", "")
    if submission_dir and submission_dir not in sys.path:
        sys.path.insert(0, submission_dir)

    import types

    from titan_optimizer import TITAN

    import submission as titan_submission

    class DlrmshapedModel(torch.nn.Module):
        """DLRM-shaped model with raw embedding chunks and an output head."""

        def __init__(self) -> None:
            super().__init__()
            self.embedding_table_chucks = []
            for i in range(2):
                chunk = torch.nn.Parameter(torch.randn(64, 16) * 0.01)
                self.register_parameter(f"embedding_chunk_{i}", chunk)
                self.embedding_table_chucks.append(chunk)
            self.bottom = torch.nn.Sequential(
                torch.nn.Linear(16, 16),
                torch.nn.ReLU(),
            )
            self.top = torch.nn.Sequential(
                torch.nn.Linear(16, 16),
                torch.nn.ReLU(),
                torch.nn.Linear(16, 1),
            )

        def forward(self, x):
            table = torch.cat(self.embedding_table_chucks, dim=0)[: x.shape[0], :16]
            h = self.bottom(x) + table
            return self.top(h)

    model = DlrmshapedModel()

    workload = types.SimpleNamespace(
        is_output_params=lambda key: key in {"top.2.weight", "top.2.bias"},
        model_params_types={},
        step_hint=100,
        eval_batch_size=16,
        model_fn=None,
        loss_fn=None,
    )

    class HParams:
        learning_rate = 1e-3
        matrix_lr = 1e-2
        weight_decay = 1e-4
        one_minus_beta1 = 0.1
        beta2 = 0.99
        eps = 1e-8
        ns_steps = 5
        conv_mode = False
        warmup_factor = 0.05

    state = titan_submission.init_optimizer_state(
        workload, model, None, HParams(), None
    )
    optimizer = state["optimizer"]
    scheduler = state["scheduler"]

    failures = []

    def group_of(param):
        for grp in optimizer.param_groups:
            if any(p is param for p in grp["params"]):
                return grp
        return None

    named = dict(model.named_parameters())
    print("param groups:")
    for grp in optimizer.param_groups:
        print(
            {
                "matrix_mode": grp.get("matrix_mode"),
                "initial_lr": grp.get("initial_lr"),
                "lr": grp["lr"],
                "weight_decay": grp["weight_decay"],
                "shapes": [tuple(p.shape) for p in grp["params"]],
            }
        )

    for name, param in named.items():
        grp = group_of(param)
        if grp is None:
            failures.append(f"{name} is not in any optimizer group")
            continue
        base_lr = grp.get("initial_lr", grp["lr"])
        is_embedding = name.startswith("embedding_chunk_")
        is_output = name in {"top.2.weight", "top.2.bias"}
        is_matrix = param.ndim == 2 and not is_embedding and not is_output
        if is_embedding or is_output:
            if grp.get("matrix_mode", False):
                failures.append(f"{name} must use the adaptive branch")
            if not math.isclose(base_lr, float(HParams.learning_rate)):
                failures.append(
                    f"{name} initial_lr={base_lr} != "
                    f"learning_rate={HParams.learning_rate}"
                )
        elif is_matrix:
            if not grp.get("matrix_mode", False):
                failures.append(f"{name} must use the Newton-Schulz branch")
            if not math.isclose(base_lr, float(HParams.matrix_lr)):
                failures.append(
                    f"{name} initial_lr={base_lr} != matrix_lr={HParams.matrix_lr}"
                )

    model.train()
    x = torch.randn(16, 16)
    loss = model(x).pow(2).mean()
    loss.backward()
    # Advance past the linear warmup so the update is not scaled to ~0.
    for _ in range(10):
        scheduler.step()
    before = {name: p.detach().clone() for name, p in named.items()}
    optimizer.step()
    scheduler.step()

    for name, param in named.items():
        if not torch.isfinite(param).all():
            failures.append(f"{name} became non-finite")
        if torch.equal(before[name], param):
            failures.append(f"{name} was not updated")

    if failures:
        print("Criteo1TB routing check: FAILED")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("Criteo1TB decoupled LR + routing + step verification: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
