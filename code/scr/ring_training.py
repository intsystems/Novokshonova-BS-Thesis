from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import platform
import re
from time import perf_counter
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm


CHECKPOINT_VERSION = 2


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def _versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
    }
    try:
        import pandas as pd

        versions["pandas"] = str(pd.__version__)
    except ImportError:
        pass
    try:
        import sklearn

        versions["scikit_learn"] = str(sklearn.__version__)
    except ImportError:
        pass
    return versions


def _safe_torch_load(path: Path, map_location: str | torch.device = "cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def atomic_torch_save(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return path


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


@dataclass(frozen=True)
class CheckpointStore:
    root: Path
    configuration_id: str

    def path(
        self,
        experiment: str,
        method: str,
        *,
        seed: int,
        dimension: int | None = None,
    ) -> Path:
        suffix = f"_d{dimension}" if dimension is not None else ""
        filename = f"{_slug(method)}_seed{seed}{suffix}_{self.configuration_id}.pt"
        return self.root / experiment / filename


def validate_checkpoint(
    payload: dict[str, Any],
    *,
    configuration_id: str,
    model_class: str,
) -> None:
    if int(payload.get("checkpoint_version", -1)) != CHECKPOINT_VERSION:
        raise ValueError("unsupported checkpoint format")
    if payload.get("configuration_id") != configuration_id:
        raise ValueError(
            "checkpoint configuration does not match the current experiment"
        )
    if payload.get("model_class") != model_class:
        raise ValueError("checkpoint model class does not match")


def _run_epoch(
    model: torch.nn.Module,
    loader,
    criterion,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    gradient_clip: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: defaultdict[str, float] = defaultdict(float)
    count = 0
    for (batch,) in loader:
        batch = batch.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            losses = criterion(model(batch), batch)
            if training:
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
        for name, value in losses.items():
            if isinstance(value, torch.Tensor) and value.ndim == 0:
                totals[name] += float(value.detach()) * len(batch)
        count += len(batch)
    return {name: total / max(count, 1) for name, total in totals.items()}


def fit_resumable(
    model: torch.nn.Module,
    train_loader,
    validation_loader,
    criterion,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    gradient_clip: float,
    checkpoint_every: int,
    checkpoint_path: Path,
    configuration_id: str,
    run_mode: str,
    device: torch.device | str,
    description: str,
    metadata: dict[str, Any] | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Train, load, or resume a model with atomic periodic checkpoints."""
    if run_mode not in {"train", "load", "resume"}:
        raise ValueError("run_mode must be 'train', 'load' or 'resume'")
    device = torch.device(device)
    model_class = type(model).__name__
    payload = None
    if checkpoint_path.exists() and run_mode in {"load", "resume"}:
        payload = _safe_torch_load(checkpoint_path, "cpu")
        validate_checkpoint(
            payload,
            configuration_id=configuration_id,
            model_class=model_class,
        )
    elif run_mode in {"load", "resume"}:
        raise FileNotFoundError(checkpoint_path)

    if run_mode == "load":
        model.load_state_dict(payload["best_model_state"])
        model.to(device).eval()
        return {
            **payload["history"],
            "best_epoch": int(payload["best_epoch"]),
            "best_validation_loss": float(payload["best_validation_loss"]),
            "elapsed_seconds": float(payload.get("elapsed_seconds", 0.0)),
            "loaded_from": str(checkpoint_path),
        }

    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, patience // 4)
    )
    history: defaultdict[str, list[float]] = defaultdict(list)
    best_loss = float("inf")
    best_state = _cpu_state_dict(model)
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1
    elapsed_before = 0.0
    if payload is not None:
        model.load_state_dict(payload["last_model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        for name, values in payload["history"].items():
            history[name].extend(values)
        best_state = payload["best_model_state"]
        best_loss = float(payload["best_validation_loss"])
        best_epoch = int(payload["best_epoch"])
        stale_epochs = int(payload.get("stale_epochs", 0))
        start_epoch = int(payload["epoch"]) + 1
        elapsed_before = float(payload.get("elapsed_seconds", 0.0))
    started = perf_counter()

    def save(epoch: int) -> None:
        atomic_torch_save(
            {
                "checkpoint_version": CHECKPOINT_VERSION,
                "configuration_id": configuration_id,
                "model_class": model_class,
                "model_metadata": metadata or {},
                "epoch": int(epoch),
                "last_model_state": _cpu_state_dict(model),
                "best_model_state": best_state,
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_epoch": int(best_epoch),
                "best_validation_loss": float(best_loss),
                "stale_epochs": int(stale_epochs),
                "history": dict(history),
                "elapsed_seconds": elapsed_before + perf_counter() - started,
                "versions": _versions(),
                "device": str(device),
            },
            checkpoint_path,
        )

    progress = tqdm(
        range(start_epoch, epochs + 1),
        desc=description,
        disable=not show_progress,
        dynamic_ncols=True,
    )
    last_epoch = start_epoch - 1
    for epoch in progress:
        last_epoch = epoch
        train_metrics = _run_epoch(
            model, train_loader, criterion, device, optimizer, gradient_clip
        )
        with torch.no_grad():
            validation_metrics = _run_epoch(
                model, validation_loader, criterion, device, None, gradient_clip
            )
        for name, value in train_metrics.items():
            history[f"train_{name}"].append(value)
        for name, value in validation_metrics.items():
            history[f"validation_{name}"].append(value)
        validation_loss = validation_metrics["loss"]
        scheduler.step(validation_loss)
        if validation_loss < best_loss - 1e-8:
            best_loss = validation_loss
            best_state = _cpu_state_dict(model)
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        progress.set_postfix(
            train=f"{train_metrics['loss']:.3g}",
            val=f"{validation_loss:.3g}",
            best=best_epoch,
            elapsed=f"{elapsed_before + perf_counter() - started:.1f}s",
        )
        if epoch % max(checkpoint_every, 1) == 0 or stale_epochs >= patience:
            save(epoch)
        if stale_epochs >= patience:
            break
    save(last_epoch)
    model.load_state_dict(best_state)
    model.to(device)
    return {
        **dict(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "elapsed_seconds": elapsed_before + perf_counter() - started,
        "checkpoint_path": str(checkpoint_path),
    }


def save_result_bundle(payload: dict[str, Any], path: Path) -> Path:
    enriched = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "versions": _versions(),
        **payload,
    }
    return atomic_torch_save(enriched, path)


def load_result_bundle(path: Path) -> dict[str, Any]:
    return _safe_torch_load(path, "cpu")
