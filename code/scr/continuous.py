from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter

import torch
from torch import nn
from tqdm.auto import tqdm


def trapezoidal_weights(grid: torch.Tensor) -> torch.Tensor:
    if grid.ndim != 1 or len(grid) < 2:
        raise ValueError("grid must be a one-dimensional vector")
    weights = torch.empty_like(grid)
    weights[0] = 0.5 * (grid[1] - grid[0])
    weights[-1] = 0.5 * (grid[-1] - grid[-2])
    weights[1:-1] = 0.5 * (grid[2:] - grid[:-2])
    return weights / weights.sum()


def interpolation_matrix(grid: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    knots = knots.to(grid)
    left = (torch.searchsorted(knots, grid, right=True) - 1).clamp(0, len(knots) - 2)
    right = left + 1
    alpha = (grid - knots[left]) / (knots[right] - knots[left])
    matrix = grid.new_zeros(len(grid), len(knots))
    matrix.scatter_add_(1, left[:, None], (1.0 - alpha)[:, None])
    matrix.scatter_add_(1, right[:, None], alpha[:, None])
    return matrix


class ContinuousBasis(nn.Module):
    def __init__(self, rank: int, n_knots: int = 64, *, orthonormal: bool = True):
        super().__init__()
        if rank > n_knots:
            raise ValueError("rank cannot exceed n_knots")
        self.rank = int(rank)
        self.orthonormal = bool(orthonormal)
        self.register_buffer("knots", torch.linspace(0.0, 1.0, n_knots))
        self.values = nn.Parameter(torch.empty(n_knots, rank))
        nn.init.orthogonal_(self.values)

    def knot_values(self) -> torch.Tensor:
        if not self.orthonormal:
            return self.values
        weights = trapezoidal_weights(self.knots.to(self.values))
        weighted = weights.sqrt()[:, None] * self.values
        vectors = []
        eps = torch.finfo(weighted.dtype).eps
        for index in range(self.rank):
            vector = weighted[:, index]
            for previous in vectors:
                vector = vector - (previous * vector).sum() * previous
            vectors.append(vector / vector.square().sum().clamp_min(eps).sqrt())
        return torch.stack(vectors, dim=1) / weights.sqrt()[:, None].clamp_min(eps)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        return interpolation_matrix(grid, self.knots) @ self.knot_values().to(grid)

    @torch.no_grad()
    def set_from_samples(self, grid: torch.Tensor, samples: torch.Tensor) -> None:
        matrix = interpolation_matrix(grid, self.knots.to(grid))
        solution = torch.linalg.lstsq(matrix.cpu(), samples.cpu()).solution
        self.values.copy_(solution.to(self.values))


def _encode(x: torch.Tensor, basis: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return torch.einsum("mr,bmk,m->brk", basis, x, weights)


def _decode(z: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    return torch.einsum("mr,brk->bmk", basis, z)


class ContinuousEDED(nn.Module):
    def __init__(
        self,
        block_ranks: Sequence[int],
        latent_dim: int,
        *,
        n_knots: int = 64,
        initial_alpha: float = 0.1,
    ):
        super().__init__()
        self.block_ranks = tuple(block_ranks)
        self.max_latent_dim = int(latent_dim)
        self.block_bases = nn.ModuleList(
            ContinuousBasis(rank, n_knots) for rank in self.block_ranks
        )
        self.final_basis = ContinuousBasis(latent_dim, n_knots)
        logits = torch.full(
            (len(self.block_ranks),),
            float(torch.logit(torch.tensor(initial_alpha))),
        )
        self.alpha_logits = nn.Parameter(logits)

    @property
    def skip_alphas(self):
        return torch.sigmoid(self.alpha_logits)

    def forward(self, x: torch.Tensor, grid: torch.Tensor):
        grid = grid.to(x)
        weights = trapezoidal_weights(grid)
        state = x
        block_inputs, block_coordinates, block_bases = [], [], []
        for basis_module, alpha in zip(self.block_bases, self.skip_alphas):
            basis = basis_module(grid)
            coordinates = _encode(state, basis, weights)
            decoded = _decode(coordinates, basis)
            block_inputs.append(state)
            block_coordinates.append(coordinates)
            block_bases.append(basis)
            state = (1.0 - alpha) * decoded + alpha * state
        final_basis = self.final_basis(grid)
        latent = _encode(state, final_basis, weights)
        return {
            "latent": latent,
            "reconstruction": _decode(latent, final_basis),
            "final_basis": final_basis,
            "weights": weights,
            "block_inputs": block_inputs,
            "block_coordinates": block_coordinates,
            "block_bases": block_bases,
            "skip_alphas": self.skip_alphas,
        }

    def decode_latent(self, latent, grid, dimension):
        basis = self.final_basis(grid.to(latent))[:, :dimension]
        return _decode(latent[:, :dimension], basis)

    @torch.no_grad()
    def initialize_from_ssa(self, hankel: torch.Tensor, grid: torch.Tensor):
        modes = weighted_ssa_modes(hankel, grid, max(self.block_ranks))
        for module in self.block_bases:
            module.set_from_samples(grid, modes[:, : module.rank])
        self.final_basis.set_from_samples(grid, modes[:, : self.max_latent_dim])


class ContinuousEEDD(nn.Module):
    def __init__(self, hidden_dims: Sequence[int], *, n_knots: int = 64):
        super().__init__()
        self.hidden_dims = tuple(hidden_dims)
        self.max_latent_dim = self.hidden_dims[-1]
        self.first_basis = ContinuousBasis(self.hidden_dims[0], n_knots, orthonormal=False)
        self.encoder_matrices = nn.ParameterList(
            nn.Parameter(torch.eye(left)[:right])
            for left, right in zip(self.hidden_dims, self.hidden_dims[1:])
        )

    def effective_basis(self, grid):
        basis = self.first_basis(grid)
        for matrix in self.encoder_matrices:
            basis = basis @ matrix.T
        return basis

    def forward(self, x: torch.Tensor, grid: torch.Tensor):
        grid = grid.to(x)
        weights = trapezoidal_weights(grid)
        basis = self.effective_basis(grid)
        latent = _encode(x, basis, weights)
        return {
            "latent": latent,
            "reconstruction": _decode(latent, basis),
            "final_basis": basis,
            "weights": weights,
            "quadrature_bases": [self.first_basis(grid)],
            "row_matrices": list(self.encoder_matrices),
        }

    def decode_latent(self, latent, grid, dimension):
        basis = self.effective_basis(grid.to(latent))[:, :dimension]
        return _decode(latent[:, :dimension], basis)

    @torch.no_grad()
    def initialize_from_ssa(self, hankel: torch.Tensor, grid: torch.Tensor):
        modes = weighted_ssa_modes(hankel, grid, self.hidden_dims[0])
        self.first_basis.set_from_samples(grid, modes)
        for matrix in self.encoder_matrices:
            matrix.zero_()
            matrix[:, : matrix.shape[0]].copy_(torch.eye(matrix.shape[0]))


def weighted_ssa_modes(hankel: torch.Tensor, grid: torch.Tensor, rank: int):
    weights = trapezoidal_weights(grid.cpu())
    trajectory = hankel.cpu().permute(1, 0, 2).reshape(hankel.shape[1], -1)
    left = torch.linalg.svd(weights.sqrt()[:, None] * trajectory, full_matrices=False).U
    return left[:, :rank] / weights.sqrt()[:, None].clamp_min(1e-12)


def _relative_error(target, reconstruction, weights):
    numerator = ((target - reconstruction).square() * weights[None, :, None]).sum((1, 2))
    denominator = (target.square() * weights[None, :, None]).sum((1, 2))
    return (numerator / denominator.clamp_min(1e-8)).mean()


def continuous_loss(model, output, target, *, block_weight, orthogonality_weight, alpha_weight):
    weights = output["weights"]
    latent = output["latent"]
    basis = output["final_basis"]
    prefix = [
        _relative_error(target, _decode(latent[:, :d], basis[:, :d]), weights)
        for d in range(1, latent.shape[1] + 1)
    ]
    nested = torch.stack(prefix).mean()
    block_terms = []
    for block_input, coordinates, block_basis in zip(
        output.get("block_inputs", []), output.get("block_coordinates", []), output.get("block_bases", [])
    ):
        block_terms.append(torch.stack([
            _relative_error(block_input, _decode(coordinates[:, :d], block_basis[:, :d]), weights)
            for d in range(1, coordinates.shape[1] + 1)
        ]).mean())
    zero = target.new_zeros(())
    block = torch.stack(block_terms).mean() if block_terms else zero
    bases = [basis, *output.get("block_bases", []), *output.get("quadrature_bases", [])]
    orth = []
    for current in bases:
        gram = current.T @ (weights[:, None] * current)
        orth.append((gram - torch.eye(len(gram), device=gram.device)).square().mean())
    for matrix in output.get("row_matrices", []):
        gram = matrix @ matrix.T
        orth.append((gram - torch.eye(len(gram), device=gram.device)).square().mean())
    orthogonality = torch.stack(orth).mean()
    alphas = output.get("skip_alphas")
    alpha = alphas.square().mean() if isinstance(alphas, torch.Tensor) else zero
    return nested + block_weight * block + orthogonality_weight * orthogonality + alpha_weight * alpha


def fit_continuous_multigrid(
    model,
    train_cases,
    validation_cases,
    *,
    epochs,
    learning_rate,
    weight_decay,
    patience,
    device,
    block_weight,
    orthogonality_weight=1e-3,
    alpha_weight=0.0,
    show_progress=True,
):
    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = {"train_loss": [], "validation_loss": []}
    started = perf_counter()
    progress = tqdm(range(1, epochs + 1), disable=not show_progress, dynamic_ncols=True)
    for epoch in progress:
        for training, cases, key in ((True, train_cases, "train_loss"), (False, validation_cases, "validation_loss")):
            model.train(training)
            total, count = 0.0, 0
            for loader, grid in cases:
                for (batch,) in loader:
                    batch, grid_device = batch.to(device), grid.to(device)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    with torch.set_grad_enabled(training):
                        loss = continuous_loss(
                            model, model(batch, grid_device), batch,
                            block_weight=block_weight,
                            orthogonality_weight=orthogonality_weight,
                            alpha_weight=alpha_weight,
                        )
                        if training:
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                            optimizer.step()
                    total += float(loss.detach()) * len(batch)
                    count += len(batch)
            history[key].append(total / max(count, 1))
        value = history["validation_loss"][-1]
        if value < best_loss - 1e-8:
            best_loss, best_epoch, stale = value, epoch, 0
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        else:
            stale += 1
        progress.set_description(f"epoch {epoch:03d} | train {history['train_loss'][-1]:.4g} | val {value:.4g}")
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    model.to(device)
    history.update(best_epoch=best_epoch, best_validation_loss=best_loss, elapsed_seconds=perf_counter() - started)
    return history


@torch.no_grad()
def continuous_curve(model, hankel, grid, *, device):
    model.eval().to(device)
    target, grid = hankel.to(device), grid.to(device)
    output = model(target, grid)
    return torch.tensor([
        float(_relative_error(target, model.decode_latent(output["latent"], grid, d), output["weights"]).cpu())
        for d in range(1, model.max_latent_dim + 1)
    ]).numpy()
