"""Paths, dataset registry/presets, canvas geometry, and shared hyperparameters."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


# Canvas geometry: 448x352 (H x W) image tiled into 32x32 patches of 14x11 pixels.
CANVAS_H = 448
CANVAS_W = 352
PATCH_H = 14
PATCH_W = 11
GRID_H = 32
GRID_W = 32
GRID = 32
WROWS = PATCH_H
WCOLS = PATCH_W
N_PATCHES = GRID_H * GRID_W     # 1024
PATCH_DIM = PATCH_H * PATCH_W   # 154
N_PIXELS = CANVAS_H * CANVAS_W  # 157696
INDEX_LAYOUT = "patch_major_14x11"

CONTROL_TOKENS = {
    "control",
    "ctrl",
    "non-targeting",
    "nontargeting",
    "ntc",
    "",
    "none",
    "nan",
    "vehicle",
}

PERTURB_TYPE_TO_ID = {"KO": 0, "Drug": 1, "OE": 2}

V3_DATASET_PRESETS: Dict[str, Dict[str, Any]] = {
    "norman2019": {
        "condition_col": "perturbation_normalized",
        "group_col": "none",
        "control_col": "perturbation_normalized",
        "control_value": "control",
        "gene_name_col": "gene_symbols",
        "perturb_type": "KO",
        "condition_mode": "gene",
    },
    "adamson2016": {
        "condition_col": "perturbation_normalized",
        "group_col": "none",
        "control_col": "perturbation_normalized",
        "control_value": "control",
        "gene_name_col": "index",
        "perturb_type": "KO",
        "condition_mode": "gene",
    },
    "replogle2022_k562": {
        "condition_col": "perturbation_normalized",
        "group_col": "cell_line",
        "control_col": "perturbation",
        "control_value": "ctrl,control,nan",
        "gene_name_col": "index",
        "perturb_type": "KO",
        "condition_mode": "gene",
    },
    "replogle2022_k562_essential": {
        "condition_col": "perturbation_normalized",
        "group_col": "cell_line",
        "control_col": "perturbation",
        "control_value": "ctrl,control,nan",
        "gene_name_col": "index",
        "perturb_type": "KO",
        "condition_mode": "gene",
    },
    "replogle2022_rpe1": {
        "condition_col": "perturbation_normalized",
        "group_col": "cell_line",
        "control_col": "perturbation",
        "control_value": "ctrl,control,nan",
        "gene_name_col": "index",
        "perturb_type": "KO",
        "condition_mode": "gene",
    },
}


def _root() -> Path:
    root = os.environ.get("PAINT_ROOT")
    if not root:
        raise RuntimeError(
            "PAINT_ROOT is not set. Point it at your prepared data directory:\n"
            "    export PAINT_ROOT=/path/to/paint-data\n"
            "See paint/config.py for the expected layout."
        )
    return Path(root)


@dataclass(frozen=True)
class Paths:
    """Resolved PAINT_ROOT asset paths."""
    root: Path
    masks: Path
    indices: Path
    encoder_ckpt: Path
    references: Path

    @classmethod
    def resolve(cls) -> "Paths":
        r = _root()
        return cls(
            root=r,
            masks=r / "external" / "masks",
            indices=r / "external" / "indices",
            encoder_ckpt=r / "checkpoints" / "encoder.pt",
            references=r / "references",
        )

    def data(self, dataset_name: str) -> Path:
        return self.root / "preprocessed" / dataset_name

    def reference(self, key: str) -> Path:
        return self.references / f"{key}_test_reference.pt"

    def deg_stats(self, dataset_name: str) -> Path:
        return self.data(dataset_name) / f"{dataset_name}_deg_stats.pkl"


@dataclass(frozen=True)
class DatasetSpec:
    """One perturbation screen: preprocessed dir, split strategy, reference key, DEG flag."""
    name: str
    split_strategy: str
    reference_key: str
    deg_stats: bool = False


DATASETS: dict[str, DatasetSpec] = {
    "norman": DatasetSpec(
        name="Norman2019",
        split_strategy="gears_simulation",
        reference_key="norman2019",
        deg_stats=False,
    ),
    "adamson": DatasetSpec(
        name="Adamson2016",
        split_strategy="condition",
        reference_key="adamson2016",
        deg_stats=True,
    ),
    "replogle_k562ess": DatasetSpec(
        name="Replogle2022_k562_essential",
        split_strategy="condition",
        reference_key="replogle2022_k562_essential",
        deg_stats=True,
    ),
    "replogle_rpe1": DatasetSpec(
        name="Replogle2022_rpe1",
        split_strategy="condition",
        reference_key="replogle2022_rpe1",
        deg_stats=True,
    ),
    "nadig_hepg2": DatasetSpec(
        name="Nadig_hepg2",
        split_strategy="condition",
        reference_key="nadig_hepg2",
        deg_stats=True,
    ),
    "nadig_jurkat": DatasetSpec(
        name="Nadig_jurkat",
        split_strategy="condition",
        reference_key="nadig_jurkat",
        deg_stats=True,
    ),
}


def get_dataset(key: str) -> DatasetSpec:
    """Return DatasetSpec for a registered dataset key."""
    if key not in DATASETS:
        raise KeyError(f"unknown dataset {key!r}; choose from {sorted(DATASETS)}")
    return DATASETS[key]


@dataclass
class TrainConfig:
    """Shared end-to-end training defaults across datasets (no per-dataset tuning)."""
    lr: float = 2e-4
    enc_lr: float = 5e-5
    wd: float = 0.1
    max_steps: int = 3000
    warmup: int = 200
    batch_size: int = 24
    ctrl_batch: int = 16
    dropout: float = 0.3
    grad_ckpt: bool = True
    transport_depth: int = 2
    d_z: int = 768
    lambda_latent: float = 1.0
    control_bank: int = 512
    z0_pool: int = 64
    z1_cells: int = 64
    eval_every: int = 300
    num_workers: int = 4
    seed: int = 42


@dataclass
class LossConfig:
    """Five-term w100 + fg_w1 population loss weights."""
    huber_delta: float = 1.0
    w_mag_global: float = 1.0
    w_mag_weighted: float = 0.5
    w_mag_top300: float = 1.0
    w_pcc_top300: float = 1.0
    w_direction: float = 1.0
    direction_margin: float = 0.05
    target_weight_power: float = 1.0
    target_weight_max: float = 10.0
    top_k: int = 300
    top300_weight: float = 100.0


__all__ = [
    "CANVAS_H",
    "CANVAS_W",
    "PATCH_H",
    "PATCH_W",
    "GRID_H",
    "GRID_W",
    "GRID",
    "WROWS",
    "WCOLS",
    "N_PATCHES",
    "PATCH_DIM",
    "N_PIXELS",
    "INDEX_LAYOUT",
    "CONTROL_TOKENS",
    "PERTURB_TYPE_TO_ID",
    "V3_DATASET_PRESETS",
    "Paths",
    "DatasetSpec",
    "DATASETS",
    "get_dataset",
    "TrainConfig",
    "LossConfig",
]
