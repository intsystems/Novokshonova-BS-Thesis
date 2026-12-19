from __future__ import annotations

import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .experiment import RingExperimentConfig, TrainedMethods
from .harth import HARTHConfig
from .models import (
    EDED,
    EEDD,
    KoopmanAutoencoder,
    MLPAutoencoder,
    TCNAutoencoder,
    UNetAutoencoder,
)


CHECKPOINT_VERSION = 1


@dataclass
class HARTHCheckpoint:
    trained: TrainedMethods
    model_config: RingExperimentConfig
    data_config: HARTHConfig
    preprocessing: dict[str, object]
    metadata: dict[str, object]


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def _versions() -> dict[str, str]:
    return {
        "python": str(platform.python_version()),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
    }


def save_harth_checkpoint(
    path: str | Path,
    trained: TrainedMethods,
    model_config: RingExperimentConfig,
    data_config: HARTHConfig,
    *,
    input_dim: int,
    train_mean: float,
    activity_labels: dict[int, str],
) -> Path:
    """Atomically save portable CPU weights for every trained model."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_config": asdict(model_config),
        "data_config": asdict(data_config),
        "input_dim": int(input_dim),
        "preprocessing": {
            "centering": "global_train_scalar_mean",
            "train_mean": float(train_mean),
            "variance_normalization": False,
        },
        "activity_labels": {int(key): value for key, value in activity_labels.items()},
        "proposed_state_dicts": {
            name: _cpu_state_dict(model)
            for name, model in trained.proposed.items()
        },
        "neural_state_dicts": {
            name: {
                int(dimension): _cpu_state_dict(model)
                for dimension, model in models.items()
            }
            for name, models in trained.neural.items()
        },
        "histories": trained.histories,
        "fit_seconds": trained.fit_seconds,
        "versions": _versions(),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return path


def _make_neural(name: str, input_dim: int, dimension: int) -> torch.nn.Module:
    constructors = {
        "MLP-AE": MLPAutoencoder,
        "U-Net": UNetAutoencoder,
        "TCN-AE": TCNAutoencoder,
        "Koopman-AE": KoopmanAutoencoder,
    }
    if name not in constructors:
        raise KeyError(f"unknown neural model in checkpoint: {name}")
    return constructors[name](input_dim, dimension)


def _safe_torch_load(path: Path, map_location: str | torch.device):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        # Compatibility with older PyTorch. Only load trusted project files.
        return torch.load(path, map_location=map_location)


def load_harth_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> HARTHCheckpoint:
    """Recreate model classes and load a Colab or local checkpoint."""
    path = Path(path)
    payload = _safe_torch_load(path, map_location)
    version = int(payload.get("checkpoint_version", -1))
    if version != CHECKPOINT_VERSION:
        raise ValueError(
            f"unsupported checkpoint version {version}; expected {CHECKPOINT_VERSION}"
        )
    model_config = RingExperimentConfig(**payload["model_config"])
    data_config = HARTHConfig(**payload["data_config"])
    input_dim = int(payload["input_dim"])

    proposed = {
        "EDED": EDED(
            input_dim,
            model_config.block_ranks,
            model_config.d_max,
            initial_alpha=model_config.initial_alpha,
        ),
        "EEDD": EEDD(input_dim, model_config.block_ranks),
    }
    for name, model in proposed.items():
        model.load_state_dict(payload["proposed_state_dicts"][name])
        model.eval()

    neural: dict[str, dict[int, torch.nn.Module]] = {}
    for name, state_dicts in payload["neural_state_dicts"].items():
        neural[name] = {}
        for raw_dimension, state_dict in state_dicts.items():
            dimension = int(raw_dimension)
            model = _make_neural(name, input_dim, dimension)
            model.load_state_dict(state_dict)
            model.eval()
            neural[name][dimension] = model

    trained = TrainedMethods(
        proposed=proposed,
        neural=neural,
        histories=payload["histories"],
        fit_seconds=payload["fit_seconds"],
    )
    return HARTHCheckpoint(
        trained=trained,
        model_config=model_config,
        data_config=data_config,
        preprocessing=payload["preprocessing"],
        metadata={
            "activity_labels": payload["activity_labels"],
            "versions": payload["versions"],
        },
    )
