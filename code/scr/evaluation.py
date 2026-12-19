from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .losses import relative_error_per_object


@torch.no_grad()
def projection_curve(
    model: torch.nn.Module,
    hankel: torch.Tensor,
    *,
    device: torch.device | str,
) -> np.ndarray:
    device = torch.device(device)
    original_device = next(model.parameters()).device
    model.eval().to(device)
    x = hankel.to(device)
    output = model(x)
    latent = output["latent"]
    values = []
    for dimension in range(1, latent.shape[1] + 1):
        reconstruction = model.decode_latent(latent, dimension)
        values.append(
            float(relative_error_per_object(x, reconstruction).mean().cpu())
        )
    model.to(original_device)
    return np.asarray(values)


@torch.no_grad()
def model_outputs(
    model: torch.nn.Module,
    hankel: torch.Tensor,
    *,
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    original_device = next(model.parameters()).device
    model.eval().to(device)
    output = model(hankel.to(device))
    result = {
        name: value.detach().cpu()
        for name, value in output.items()
        if isinstance(value, torch.Tensor)
    }
    model.to(original_device)
    return result


@torch.no_grad()
def decode_latent_on_device(
    model: torch.nn.Module,
    latent: torch.Tensor,
    dimension: int,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Decode CPU coordinates on the model device and return a CPU tensor."""
    original_device = next(model.parameters()).device
    model.eval().to(device)
    reconstruction = model.decode_latent(
        latent.to(device), dimension
    ).detach().cpu()
    model.to(original_device)
    return reconstruction


@torch.no_grad()
def neural_curve(
    models_by_dimension: dict[int, torch.nn.Module],
    hankel: torch.Tensor,
    *,
    device: torch.device | str,
) -> np.ndarray:
    values = []
    for dimension in sorted(models_by_dimension):
        output = model_outputs(
            models_by_dimension[dimension], hankel, device=device
        )
        values.append(
            float(
                relative_error_per_object(
                    hankel.cpu(), output["reconstruction"]
                ).mean()
            )
        )
    return np.asarray(values)


def select_elbow(values: np.ndarray) -> int:
    """Maximum distance to the endpoint chord in log-error coordinates."""
    error = np.asarray(values, dtype=float)
    if error.ndim != 1 or len(error) < 3:
        return int(np.argmin(error) + 1)
    x = np.linspace(0.0, 1.0, len(error))
    y = np.log10(np.clip(error, 1e-12, None))
    y = (y - y.min()) / max(y.max() - y.min(), 1e-12)
    start = np.array([x[0], y[0]])
    end = np.array([x[-1], y[-1]])
    points = np.column_stack([x, y])
    chord = end - start
    distance = np.abs(np.cross(chord, points - start)) / np.linalg.norm(chord)
    return int(np.argmax(distance) + 1)


def fit_global_affine(
    latent: torch.Tensor, target: torch.Tensor, dimension: int
) -> torch.Tensor:
    x = latent[:, :dimension].permute(0, 2, 1).reshape(-1, dimension).double()
    y = target.permute(0, 2, 1).reshape(-1, target.shape[1]).double()
    design = torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype)], dim=1)
    return torch.linalg.lstsq(design, y).solution


def apply_global_affine(
    latent: torch.Tensor, mapping: torch.Tensor, dimension: int
) -> torch.Tensor:
    x = latent[:, :dimension].permute(0, 2, 1).reshape(-1, dimension).double()
    design = torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype)], dim=1)
    prediction = design @ mapping
    return prediction.reshape(
        latent.shape[0], latent.shape[2], prediction.shape[1]
    ).permute(0, 2, 1).float()


def align_and_score(
    train_latent: torch.Tensor,
    test_latent: torch.Tensor,
    train_states: torch.Tensor,
    test_states: torch.Tensor,
    *,
    dimension: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    mapping = fit_global_affine(train_latent, train_states, dimension)
    aligned = apply_global_affine(test_latent, mapping, dimension)
    residual = (aligned - test_states).square().sum()
    centered = test_states - test_states.mean(dim=(0, 2), keepdim=True)
    total = centered.square().sum().clamp_min(1e-12)
    nrmse = torch.sqrt(
        (aligned - test_states).square().mean()
        / test_states.square().mean().clamp_min(1e-12)
    )
    return aligned, {
        "state_R2": float(1.0 - residual / total),
        "state_NRMSE": float(nrmse),
    }


def subspace_distance(
    basis: torch.Tensor, true_basis: torch.Tensor, dimension: int = 3
) -> float:
    first = torch.linalg.qr(basis[:, :dimension].double(), mode="reduced").Q
    second = torch.linalg.qr(
        true_basis[:, :dimension].double(), mode="reduced"
    ).Q
    distance = torch.linalg.matrix_norm(first @ first.T - second @ second.T)
    return float(distance / np.sqrt(2.0 * dimension))


def make_summary(
    *,
    curves: dict[str, dict[str, np.ndarray]],
    coordinate_metrics: dict[str, dict[str, float]],
    parameter_counts: dict[str, int],
    fit_seconds: dict[str, float],
    true_dimension: int,
) -> pd.DataFrame:
    rows = []
    for method, split_curves in curves.items():
        selected = select_elbow(split_curves["validation"])
        row = {
            "method": method,
            "selected_d": selected,
            "test_error_d3": split_curves["test"][true_dimension - 1],
            "test_error_selected_d": split_curves["test"][selected - 1],
            "parameters": parameter_counts.get(method, 0),
            "fit_seconds": fit_seconds.get(method, np.nan),
        }
        row.update(coordinate_metrics.get(method, {}))
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")
