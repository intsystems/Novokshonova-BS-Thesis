from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch

from .initialization import initialize_model
from .losses import OrderedProjectionLoss
from .models import EDED, EEDD
from .ring_analysis import RingAnalysis, analyse_method_pool
from .ring_config import BASE_METHODS, PRIMARY_METHODS, RingStudyConfig
from .ring_data import (
    RingPopulation,
    RingStudyDataset,
    make_multichannel_ring_dataset,
    make_ring_population,
    make_scalar_ring_dataset,
    materialize_scalar_dataset,
)
from .ring_io import project_paths, save_run_metadata, save_table
from .ring_methods import MethodEvaluation, MethodPool, evaluate_method_pool, fit_method_pool
from .ring_ssa import fit_pooled_ssa
from .ring_training import CheckpointStore, fit_resumable


@dataclass
class ExperimentRun:
    data: RingStudyDataset
    pool: MethodPool
    evaluation: MethodEvaluation
    analysis: RingAnalysis
    paths: dict[str, Path]


@dataclass
class SweepRun:
    summary: pd.DataFrame
    selections: pd.DataFrame
    runs: dict[Any, ExperimentRun]
    paths: dict[str, Path]


@dataclass
class InitializationRun:
    runs: pd.DataFrame
    histories: dict[tuple[str, str, int], dict[str, Any]]
    models: dict[tuple[str, str, int], torch.nn.Module]
    paths: dict[str, Path]


class _NoSkipEDED(EDED):
    @property
    def skip_alphas(self) -> torch.Tensor:
        return torch.zeros_like(self.alpha_logits)


class _FullBottleneckLoss(torch.nn.Module):
    def __init__(self, base: OrderedProjectionLoss) -> None:
        super().__init__()
        self.base = base

    def forward(self, output, target):
        terms = self.base(output, target)
        terms["loss"] = (
            terms["reconstruction"]
            + self.base.block_nested_weight * terms["block_nested"]
            + self.base.orthogonality_weight * terms["orthogonality"]
            + self.base.alpha_weight * terms["alpha"]
        )
        return terms


def run_method_comparison(
    config: RingStudyConfig,
    *,
    project_root: Path,
    experiment: str,
    device: torch.device | str,
    data: RingStudyDataset | None = None,
    methods: tuple[str, ...] = PRIMARY_METHODS,
    seed: int | None = None,
) -> ExperimentRun:
    config.validate()
    paths = project_paths(project_root, experiment)
    dataset = make_scalar_ring_dataset(config.data) if data is None else data
    pool = fit_method_pool(
        dataset,
        config,
        methods=methods,
        experiment_id=experiment,
        checkpoint_root=(
            project_root / "code" / "results" / "checkpoints" / "ring_system"
        ),
        device=device,
        seed=seed,
    )
    evaluation = evaluate_method_pool(dataset, pool, config, device=device)
    analysis = analyse_method_pool(dataset, pool, evaluation, config)
    save_table(analysis.summary, paths["tables"], "metrics")
    save_table(analysis.selections, paths["tables"], "dimension_selection")
    save_table(analysis.object_state_metrics, paths["tables"], "state_metrics_by_object")
    if not analysis.principal_angles.empty:
        save_table(analysis.principal_angles, paths["tables"], "principal_angles")
    save_run_metadata(
        paths["metadata"],
        config=config,
        device=device,
        split_indices={
            "train": dataset.train.split_indices,
            "validation": dataset.validation.split_indices,
            "test": dataset.test.split_indices,
        },
        extra={"methods": methods, "train_mean": dataset.train_mean},
    )
    return ExperimentRun(dataset, pool, evaluation, analysis, paths)


def run_base_experiment(
    config: RingStudyConfig,
    *,
    project_root: Path,
    device: torch.device | str,
    methods: tuple[str, ...] = BASE_METHODS,
) -> SweepRun:
    """Independent repeats for noisy data plus one clean diagnostic run."""
    paths = project_paths(project_root, "01")
    runs: dict[Any, ExperimentRun] = {}
    summaries, selections = [], []
    for repeat in range(config.base_repeats):
        seed = config.data.seed + repeat
        repeat_config = replace(config, data=replace(config.data, seed=seed))
        run = run_method_comparison(
            repeat_config,
            project_root=project_root,
            experiment=f"01/repeat_{repeat:02d}",
            device=device,
            methods=methods,
            seed=seed,
        )
        run.analysis.summary.insert(0, "repeat", repeat)
        run.analysis.summary.insert(0, "condition", "noisy")
        run.analysis.selections.insert(0, "repeat", repeat)
        run.analysis.selections.insert(0, "condition", "noisy")
        summaries.append(run.analysis.summary)
        selections.append(run.analysis.selections)
        runs[("noisy", repeat)] = run
    clean_config = replace(
        config,
        data=replace(config.data, noise_std=0.0),
        base_repeats=1,
    )
    clean_run = run_method_comparison(
        clean_config,
        project_root=project_root,
        experiment="01/clean",
        device=device,
        methods=methods,
        seed=config.data.seed + 900,
    )
    clean_run.analysis.summary.insert(0, "repeat", 0)
    clean_run.analysis.summary.insert(0, "condition", "clean")
    clean_run.analysis.selections.insert(0, "repeat", 0)
    clean_run.analysis.selections.insert(0, "condition", "clean")
    summaries.append(clean_run.analysis.summary)
    selections.append(clean_run.analysis.selections)
    runs[("clean", 0)] = clean_run
    summary = pd.concat(summaries, ignore_index=True)
    selection = pd.concat(selections, ignore_index=True)
    save_table(summary, paths["tables"], "all_runs")
    save_table(selection, paths["tables"], "all_dimension_selections")
    return SweepRun(summary, selection, runs, paths)


def run_multichannel_experiment(
    config: RingStudyConfig,
    *,
    project_root: Path,
    device: torch.device | str,
) -> SweepRun:
    paths = project_paths(project_root, "02")
    runs, summaries, selections = {}, [], []
    reduced = ("SHAPE-EDED", "SHAPE-EEDD", "Pooled SSA", "Weighted Pooled SSA")
    for observed_dim in config.observed_dimensions:
        methods = PRIMARY_METHODS if observed_dim == 15 else reduced
        data = make_multichannel_ring_dataset(config.data, observed_dim)
        run = run_method_comparison(
            config,
            project_root=project_root,
            experiment=f"02/p_{observed_dim}",
            device=device,
            data=data,
            methods=methods,
            seed=config.data.seed + observed_dim,
        )
        run.analysis.summary.insert(0, "observed_dim", observed_dim)
        run.analysis.selections.insert(0, "observed_dim", observed_dim)
        summaries.append(run.analysis.summary)
        selections.append(run.analysis.selections)
        runs[observed_dim] = run
    summary = pd.concat(summaries, ignore_index=True)
    selection = pd.concat(selections, ignore_index=True)
    save_table(summary, paths["tables"], "multichannel_metrics")
    save_table(selection, paths["tables"], "multichannel_selection")
    return SweepRun(summary, selection, runs, paths)


def _noise_methods(config: RingStudyConfig, sigma: float) -> tuple[str, ...]:
    main = ("SHAPE-EDED", "SHAPE-EEDD", "Pooled SSA", "Weighted Pooled SSA")
    if config.profile == "full" or sigma in {0.0, 0.1, 1.0}:
        return PRIMARY_METHODS
    return main


def run_noise_experiment(
    config: RingStudyConfig,
    *,
    project_root: Path,
    device: torch.device | str,
) -> SweepRun:
    """Train at every sigma and evaluate fixed checkpoints on every test sigma."""
    paths = project_paths(project_root, "03")
    population = make_ring_population(config.data)
    runs: dict[Any, ExperimentRun] = {}
    summaries, selections = [], []
    for train_sigma in config.noise_levels:
        train_data = materialize_scalar_dataset(
            population,
            config.data,
            train_noise_std=train_sigma,
            validation_noise_std=train_sigma,
            test_noise_std=train_sigma,
        )
        methods = _noise_methods(config, train_sigma)
        base = run_method_comparison(
            config,
            project_root=project_root,
            experiment=f"03/train_{train_sigma:g}",
            device=device,
            data=train_data,
            methods=methods,
            seed=config.data.seed + int(round(1000 * train_sigma)),
        )
        selected = base.analysis.selected_dimensions
        for test_sigma in config.noise_levels:
            test_data = materialize_scalar_dataset(
                population,
                config.data,
                train_noise_std=train_sigma,
                validation_noise_std=train_sigma,
                test_noise_std=test_sigma,
            )
            evaluation = evaluate_method_pool(test_data, base.pool, config, device=device)
            analysis = analyse_method_pool(test_data, base.pool, evaluation, config)
            # Selection and train affine map are tied to the training/validation row.
            analysis.selected_dimensions.update(selected)
            analysis.summary.insert(0, "sigma_test", test_sigma)
            analysis.summary.insert(0, "sigma_train", train_sigma)
            summaries.append(analysis.summary)
            runs[(train_sigma, test_sigma)] = ExperimentRun(
                test_data, base.pool, evaluation, analysis, base.paths
            )
        base.analysis.selections.insert(0, "sigma_train", train_sigma)
        selections.append(base.analysis.selections)
    summary = pd.concat(summaries, ignore_index=True)
    selection = pd.concat(selections, ignore_index=True)
    save_table(summary, paths["tables"], "noise_transfer_metrics")
    save_table(selection, paths["tables"], "noise_dimension_selection")
    return SweepRun(summary, selection, runs, paths)


def run_initialization_experiment(
    config: RingStudyConfig,
    *,
    project_root: Path,
    device: torch.device | str,
) -> InitializationRun:
    paths = project_paths(project_root, "04")
    data = make_scalar_ring_dataset(config.data)
    ssa = fit_pooled_ssa(data.train.hankel, max(config.model.block_ranks))
    store = CheckpointStore(
        project_root / "code" / "results" / "checkpoints" / "ring_system",
        config.fingerprint(),
    )
    rows, histories, models = [], {}, {}
    strategies = ("SSA", "Orthogonal", "Xavier", "Gaussian")

    from .ring_methods import _make_loaders

    for architecture_index, architecture in enumerate(("EDED", "EEDD")):
        for strategy_index, strategy in enumerate(strategies):
            for repeat in range(config.initialization_repeats):
                seed = config.data.seed + 10_000 * architecture_index + 1_000 * strategy_index + repeat
                torch.manual_seed(seed)
                if architecture == "EDED":
                    model = EDED(
                        data.train.hankel.shape[1],
                        config.model.block_ranks,
                        config.model.d_max,
                        initial_alpha=config.model.initial_alpha,
                    )
                    block_weight = config.model.block_nested_weight
                    alpha_weight = config.model.alpha_weight
                else:
                    prefix = tuple(rank for rank in config.model.block_ranks if rank > config.model.d_max)
                    model = EEDD(data.train.hankel.shape[1], (*prefix, config.model.d_max))
                    block_weight = 0.0
                    alpha_weight = 0.0
                initialize_model(
                    model,
                    strategy,
                    ssa_basis=ssa.basis,
                    gaussian_scale=1.0,
                )
                criterion = OrderedProjectionLoss(
                    block_nested_weight=block_weight,
                    orthogonality_weight=config.model.orthogonality_weight,
                    alpha_weight=alpha_weight,
                )
                with torch.no_grad():
                    initial_loss = criterion(model(data.validation.hankel), data.validation.hankel)
                train_loader, validation_loader = _make_loaders(data, config, seed)
                checkpoint = store.path(
                    f"04/{architecture.lower()}_{strategy.lower()}",
                    architecture,
                    seed=seed,
                    dimension=config.model.d_max,
                )
                history = fit_resumable(
                    model,
                    train_loader,
                    validation_loader,
                    criterion,
                    epochs=config.training.projection_epochs,
                    learning_rate=config.training.learning_rate,
                    weight_decay=config.training.weight_decay,
                    patience=config.training.patience,
                    gradient_clip=config.training.gradient_clip,
                    checkpoint_every=config.training.checkpoint_every,
                    checkpoint_path=checkpoint,
                    configuration_id=config.fingerprint(),
                    run_mode=config.run_mode,
                    device=device,
                    description=f"04: {architecture}, {strategy}, repeat {repeat + 1}",
                    metadata={"architecture": architecture, "initialization": strategy, "repeat": repeat},
                    show_progress=config.training.show_progress,
                )
                model.cpu()
                name = f"SHAPE-{architecture}"
                pool = MethodPool(
                    nested_models={name: model},
                    neural_models={},
                    spectral_models={},
                    histories={name: history},
                    fit_seconds={name: float(history["elapsed_seconds"])},
                    trainable_parameters={name: sum(p.numel() for p in model.parameters())},
                    stored_coefficients={name: sum(p.numel() for p in model.parameters())},
                )
                evaluation = evaluate_method_pool(data, pool, config, device=device)
                analysis = analyse_method_pool(data, pool, evaluation, config)
                metric = analysis.summary.iloc[0].to_dict()
                validation_history = np.asarray(history.get("validation_loss", history.get("validation_loss", [])), dtype=float)
                rows.append(
                    {
                        "architecture": architecture,
                        "initialization": strategy,
                        "repeat": repeat,
                        "seed": seed,
                        "ssa_basis_seconds": ssa.fit_seconds if strategy == "SSA" else 0.0,
                        "initial_loss": float(initial_loss["loss"]),
                        "initial_reconstruction": float(initial_loss["reconstruction"]),
                        "initial_orthogonality": float(initial_loss["orthogonality"]),
                        "best_epoch": history["best_epoch"],
                        "fit_seconds": history["elapsed_seconds"] + (ssa.fit_seconds if strategy == "SSA" else 0.0),
                        "validation_loss_auc": (
                            float(np.trapezoid(validation_history) / max(len(validation_history) - 1, 1))
                            if len(validation_history) else np.nan
                        ),
                        "test_error_d3": metric.get("test_error_d3", np.nan),
                        "selected_d": metric.get("selected_d", np.nan),
                        "subspace_distance": metric.get("subspace_distance", np.nan),
                        "state_R2": metric.get("state_R2", np.nan),
                    }
                )
                key = (architecture, strategy, repeat)
                histories[key] = history
                models[key] = model
    table = pd.DataFrame(rows)
    save_table(table, paths["tables"], "initialization_runs")
    aggregate = table.groupby(["architecture", "initialization"], as_index=False).agg(
        {column: ["mean", "std"] for column in ("initial_loss", "best_epoch", "fit_seconds", "test_error_d3", "subspace_distance", "state_R2")}
    )
    aggregate.columns = ["_".join(filter(None, map(str, column))).rstrip("_") for column in aggregate.columns]
    save_table(aggregate, paths["tables"], "initialization_summary")
    return InitializationRun(table, histories, models, paths)


def run_ablation_experiment(
    config: RingStudyConfig,
    *,
    project_root: Path,
    device: torch.device | str,
) -> ExperimentRun:
    paths = project_paths(project_root, "05")
    data = make_scalar_ring_dataset(config.data)
    ssa = fit_pooled_ssa(data.train.hankel, max(config.model.block_ranks))
    store = CheckpointStore(
        project_root / "code" / "results" / "checkpoints" / "ring_system",
        config.fingerprint(),
    )
    from .ring_methods import OrderedLinearAutoencoder, _make_loaders

    variants = {
        "EDED (full)": ("eded", {}),
        "EEDD (full)": ("eedd", {}),
        "Ordered linear AE": ("linear", {}),
        "EDED (no skip)": ("no_skip", {}),
        "EDED (no intermediate loss)": ("eded", {"block": 0.0}),
        "EDED (no orthogonality)": ("eded", {"orth": 0.0}),
        "EEDD (no orthogonality)": ("eedd", {"orth": 0.0}),
        "EDED (full bottleneck loss)": ("eded", {"full_only": True}),
        "EEDD (full bottleneck loss)": ("eedd", {"full_only": True}),
    }
    nested, histories, fit_seconds, trainable, stored = {}, {}, {}, {}, {}
    input_dim = data.train.hankel.shape[1]
    prefix = tuple(rank for rank in config.model.block_ranks if rank > config.model.d_max)
    for index, (name, (kind, options)) in enumerate(variants.items()):
        seed = config.data.seed + 5000 + index
        torch.manual_seed(seed)
        if kind == "eedd":
            model = EEDD(input_dim, (*prefix, config.model.d_max))
            block_weight = 0.0
            alpha_weight = 0.0
        elif kind == "linear":
            model = OrderedLinearAutoencoder(input_dim, config.model.d_max)
            block_weight = 0.0
            alpha_weight = 0.0
        elif kind == "no_skip":
            model = _NoSkipEDED(
                input_dim,
                config.model.block_ranks,
                config.model.d_max,
                initial_alpha=config.model.initial_alpha,
            )
            block_weight = config.model.block_nested_weight
            alpha_weight = 0.0
            model.alpha_logits.requires_grad_(False)
        else:
            model = EDED(
                input_dim,
                config.model.block_ranks,
                config.model.d_max,
                initial_alpha=config.model.initial_alpha,
            )
            block_weight = config.model.block_nested_weight
            alpha_weight = config.model.alpha_weight
        model.initialize_from_basis(ssa.basis)
        base_loss = OrderedProjectionLoss(
            block_nested_weight=float(options.get("block", block_weight)),
            orthogonality_weight=float(options.get("orth", config.model.orthogonality_weight)),
            alpha_weight=alpha_weight,
        )
        criterion = _FullBottleneckLoss(base_loss) if options.get("full_only") else base_loss
        train_loader, validation_loader = _make_loaders(data, config, seed)
        history = fit_resumable(
            model,
            train_loader,
            validation_loader,
            criterion,
            epochs=config.training.projection_epochs,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            patience=config.training.patience,
            gradient_clip=config.training.gradient_clip,
            checkpoint_every=config.training.checkpoint_every,
            checkpoint_path=store.path("05", name, seed=seed, dimension=config.model.d_max),
            configuration_id=config.fingerprint(),
            run_mode=config.run_mode,
            device=device,
            description=f"05: {name}",
            metadata={"variant": name},
            show_progress=config.training.show_progress,
        )
        model.cpu()
        nested[name] = model
        histories[name] = history
        fit_seconds[name] = float(history["elapsed_seconds"])
        trainable[name] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        stored[name] = sum(p.numel() for p in model.parameters())
    pool = MethodPool(nested, {}, {}, histories, fit_seconds, trainable, stored)
    evaluation = evaluate_method_pool(data, pool, config, device=device)
    analysis = analyse_method_pool(data, pool, evaluation, config)
    diagnostics = []
    for name, model in nested.items():
        with torch.no_grad():
            output = model(data.validation.hankel)
            basis = output["final_basis"]
            gram = basis.T @ basis
            orthogonality_error = float(
                (gram - torch.eye(len(gram), dtype=gram.dtype)).square().mean()
            )
            singular = torch.linalg.svdvals(basis)
            effective_rank = int((singular > singular.max() * 1e-6).sum())
        diagnostics.append(
            {
                "method": name,
                "mean_prefix_error": float(np.mean(evaluation.test_curves[name])),
                "orthogonality_error": orthogonality_error,
                "effective_rank": effective_rank,
            }
        )
    analysis.summary = analysis.summary.merge(pd.DataFrame(diagnostics), on="method", how="left")
    save_table(analysis.summary, paths["tables"], "ablation_metrics")
    save_table(analysis.selections, paths["tables"], "ablation_selection")
    return ExperimentRun(data, pool, evaluation, analysis, paths)


def run_dimension_stability(
    config: RingStudyConfig,
    *,
    project_root: Path,
    device: torch.device | str,
) -> SweepRun:
    """Sensitivity sweep; every dimension is selected on validation only."""
    paths = project_paths(project_root, "07")
    methods = ("SHAPE-EDED", "SHAPE-EEDD", "Pooled SSA", "Weighted Pooled SSA")
    variants: list[tuple[str, float, RingStudyConfig]] = []
    for d_max in config.d_max_values:
        ranks = tuple(sorted({max(d_max + 1, rank) for rank in config.model.block_ranks}, reverse=True))
        if ranks[-1] < d_max:
            ranks = (*ranks, d_max)
        variants.append(("d_max", float(d_max), replace(config, model=replace(config.model, d_max=d_max, block_ranks=ranks))))
    for sigma in config.noise_levels:
        variants.append(("noise_std", sigma, replace(config, data=replace(config.data, noise_std=sigma))))
    for count in config.train_object_counts:
        variants.append(("n_train", float(count), replace(config, data=replace(config.data, n_train=count))))
    for window in config.window_lengths:
        variants.append(("window_seconds", window, replace(config, data=replace(config.data, window_seconds=window))))
    for ratio in config.amplitude_ratios:
        variants.append(("amplitude_ratio", ratio, replace(config, data=replace(config.data, radius_scale=ratio, level_scale=1.0))))

    runs, summaries, selections = {}, [], []
    for index, (factor, value, variant) in enumerate(variants):
        run = run_method_comparison(
            variant,
            project_root=project_root,
            experiment=f"07/{factor}_{value:g}",
            device=device,
            methods=methods,
            seed=config.data.seed + 100 * index,
        )
        run.analysis.summary.insert(0, "factor_value", value)
        run.analysis.summary.insert(0, "factor", factor)
        run.analysis.selections.insert(0, "factor_value", value)
        run.analysis.selections.insert(0, "factor", factor)
        summaries.append(run.analysis.summary)
        selections.append(run.analysis.selections)
        runs[(factor, value)] = run
    summary = pd.concat(summaries, ignore_index=True)
    selection = pd.concat(selections, ignore_index=True)
    save_table(summary, paths["tables"], "dimension_stability_metrics")
    save_table(selection, paths["tables"], "dimension_stability_selection")
    return SweepRun(summary, selection, runs, paths)
