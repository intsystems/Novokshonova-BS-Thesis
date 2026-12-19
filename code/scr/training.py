from __future__ import annotations

from collections import defaultdict
from time import perf_counter

import torch
from tqdm.auto import tqdm


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def _run_epoch(
    model: torch.nn.Module,
    loader,
    criterion,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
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
            output = model(batch)
            losses = criterion(output, batch)
            if training:
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
        for name, value in losses.items():
            if value.ndim == 0:
                totals[name] += float(value.detach()) * len(batch)
        count += len(batch)
    return {name: value / max(count, 1) for name, value in totals.items()}


def fit_model(
    model: torch.nn.Module,
    train_loader,
    validation_loader,
    criterion,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    device: torch.device | str,
    description: str,
    show_progress: bool = True,
) -> dict[str, object]:
    """Train with validation early stopping and restore the best state."""
    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(3, patience // 4)
    )
    history: defaultdict[str, list[float]] = defaultdict(list)
    best_loss = float("inf")
    best_state = _cpu_state_dict(model)
    best_epoch = 0
    stale_epochs = 0
    started = perf_counter()
    progress = tqdm(
        range(1, epochs + 1),
        desc=description,
        disable=not show_progress,
        dynamic_ncols=True,
    )
    for epoch in progress:
        train_metrics = _run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        with torch.no_grad():
            validation_metrics = _run_epoch(
                model, validation_loader, criterion, device, None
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
            elapsed=f"{perf_counter() - started:.1f}s",
        )
        if stale_epochs >= patience:
            break
    model.load_state_dict(best_state)
    model.to(device)
    result: dict[str, object] = dict(history)
    result["best_epoch"] = best_epoch
    result["best_validation_loss"] = best_loss
    result["elapsed_seconds"] = perf_counter() - started
    return result
