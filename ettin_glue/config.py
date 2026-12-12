"""Central configuration: model names, GLUE task specs, the paper's numbers, run profiles.

Everything that the experiments depend on lives here, so the rest of the code has no
hard-coded numbers.  Facts below were checked against:
  * the Ettin paper (arXiv 2507.11412), appendix on GLUE fine-tuning and Table 7
  * the ModernBERT / bert24 GLUE code that the paper says it re-uses
    (optimizer, schedule, max length, metrics).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

HF_ORG = "jhu-clsp"
SIZES = ("17m", "32m", "68m")
ARCHS = ("encoder", "decoder")


def model_id(arch: str, size: str) -> str:
    """Hugging Face repo name, e.g. jhu-clsp/ettin-encoder-17m.

    If the environment variable ETTIN_LOCAL_MODELS points to a folder that contains
    `<arch>-<size>` (used by the offline smoke test), that local folder is used instead.
    """
    local_root = os.environ.get("ETTIN_LOCAL_MODELS")
    if local_root:
        p = Path(local_root) / f"{arch}-{size}"
        if p.exists():
            return str(p)
    return f"{HF_ORG}/ettin-{arch}-{size}"


# --------------------------------------------------------------------------------------
# GLUE tasks
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TaskSpec:
    name: str
    hf_config: str                 # config name in the Hugging Face dataset nyu-mll/glue
    text_keys: tuple               # (first text column, second text column or None)
    num_labels: int                # 1 means regression (STS-B)
    eval_splits: dict              # label -> split name ("" is the only split for most tasks)
    paper_max_epochs: int          # largest epoch value in the paper's search grid
    needs_mnli_init: bool = False  # RTE, MRPC, STS-B start from the best MNLI checkpoint
    n_train: int = 0               # number of training examples (used only for time estimates)

    @property
    def regression(self) -> bool:
        return self.num_labels == 1


TASKS: dict[str, TaskSpec] = {
    "cola": TaskSpec("cola", "cola", ("sentence", None), 2, {"": "validation"}, 12, False, 8551),
    "sst2": TaskSpec("sst2", "sst2", ("sentence", None), 2, {"": "validation"}, 4, False, 67349),
    "mrpc": TaskSpec("mrpc", "mrpc", ("sentence1", "sentence2"), 2, {"": "validation"}, 12, True, 3668),
    "stsb": TaskSpec("stsb", "stsb", ("sentence1", "sentence2"), 1, {"": "validation"}, 12, True, 5749),
    "qqp": TaskSpec("qqp", "qqp", ("question1", "question2"), 2, {"": "validation"}, 12, False, 363846),
    "mnli": TaskSpec("mnli", "mnli", ("premise", "hypothesis"), 3,
                     {"m": "validation_matched", "mm": "validation_mismatched"}, 4, False, 392702),
    "qnli": TaskSpec("qnli", "qnli", ("question", "sentence"), 2, {"": "validation"}, 12, False, 104743),
    "rte": TaskSpec("rte", "rte", ("sentence1", "sentence2"), 2, {"": "validation"}, 4, True, 2490),
}

# Column order used in the paper's table.
PAPER_TASK_ORDER = ["cola", "sst2", "mrpc", "stsb", "qqp", "mnli", "qnli", "rte"]
# Order in which we run tasks: cheap ones first, MNLI early (three tasks need it), big ones last.
RUN_ORDER = ["cola", "mnli", "rte", "mrpc", "stsb", "sst2", "qnli", "qqp"]

# --------------------------------------------------------------------------------------
# Numbers from the paper (Table 7 and the MNLI table in the appendix)
# --------------------------------------------------------------------------------------
PAPER_ENCODER_GLUE = {
    "17m": dict(cola=43.9, sst2=91.2, mrpc=86.0, stsb=87.2, qqp=89.8, mnli=79.5, qnli=87.3, rte=69.0, avg=79.2),
    "32m": dict(cola=57.4, sst2=92.0, mrpc=89.7, stsb=89.5, qqp=91.0, mnli=83.4, qnli=90.7, rte=74.7, avg=83.5),
    "68m": dict(cola=64.8, sst2=94.4, mrpc=92.2, stsb=91.1, qqp=91.9, mnli=87.0, qnli=92.9, rte=83.8, avg=87.2),
}
PAPER_MNLI = {
    "encoder": {"17m": 79.5, "32m": 83.4, "68m": 87.0},
    "decoder": {"17m": 77.6, "32m": 80.4, "68m": 83.9},
}

# --------------------------------------------------------------------------------------
# Optimisation details copied from the ModernBERT GLUE code (which the paper re-uses)
#   * DecoupledAdamW, betas (0.9, 0.98), eps 1e-6
#   * linear warm-up for 6 % of training, then linear decay to 0
#   * bf16 mixed precision, max sequence length 256
# --------------------------------------------------------------------------------------
BETAS = (0.9, 0.98)
EPS = 1e-6

PAPER_LRS = (1e-5, 3e-5, 5e-5, 8e-5, 1e-4)


@dataclass(frozen=True)
class Profile:
    """One complete experiment budget."""
    name: str
    lrs: tuple
    epochs: dict                    # task -> number of epochs (length of the LR schedule)
    seeds_per_task: dict            # task -> number of seeds in the seed stage
    weight_decay: float = 1e-5
    batch_size: int = 32
    max_len: int = 256
    warmup_ratio: float = 0.06
    sweep_seed: int = 42
    seed_pool: tuple = (101, 202, 303, 404, 505)
    description: str = ""


def _seeds(n_small=3, n_big=1):
    return {"cola": n_small, "sst2": n_small, "mrpc": n_small, "stsb": n_small, "rte": n_small,
            "qnli": n_small, "mnli": n_big, "qqp": n_big}


PROFILES: dict[str, Profile] = {
    # Tiny and fast, used by the offline smoke test only.
    "smoke": Profile(
        name="smoke", lrs=(1e-3, 3e-3),
        epochs={t: 2 for t in TASKS}, seeds_per_task=_seeds(2, 2),
        batch_size=8, max_len=64,
        description="Pipeline test on synthetic data. Numbers are meaningless."),
    # Real data, one learning rate, few epochs: finishes in a few hours even for 68m.
    "quick": Profile(
        name="quick", lrs=(5e-5,),
        epochs={"mnli": 1, "sst2": 2, "qqp": 1, "qnli": 2, "cola": 5, "mrpc": 5, "stsb": 5, "rte": 4},
        seeds_per_task=_seeds(1, 1),
        description="Sanity run on real data. Gives rough scores, not paper-quality ones."),
    # Recommended: the proposal's plan (all 5 learning rates, best epoch kept) with capped epochs
    # on the two biggest tasks that would otherwise take days.
    "standard": Profile(
        name="standard", lrs=PAPER_LRS,
        epochs={"mnli": 4, "sst2": 4, "rte": 4, "cola": 12, "mrpc": 12, "stsb": 12, "qnli": 5, "qqp": 3},
        seeds_per_task=_seeds(3, 1),
        description="Proposal plan. 5 LRs, paper epochs except QNLI capped at 5 and QQP at 3."),
    # The proposal's plan with no caps at all (paper's largest epoch value everywhere).
    "full": Profile(
        name="full", lrs=PAPER_LRS,
        epochs={t: s.paper_max_epochs for t, s in TASKS.items()},
        seeds_per_task=_seeds(3, 3),
        description="No epoch caps and 3 seeds on every task. Expect days on a laptop GPU."),
}
