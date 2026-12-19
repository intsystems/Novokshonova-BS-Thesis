from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from matplotlib import pyplot as plt

from .ring_config import RingStudyConfig
from .ring_experiments import (
    run_ablation_experiment,
    run_base_experiment,
    run_dimension_stability,
    run_initialization_experiment,
    run_multichannel_experiment,
    run_noise_experiment,
)
from .ring_figures import (
    configure_publication_style,
    plot_basis_functions,
    plot_dimension_curves,
    plot_metric_by_parameter,
    plot_noise_heatmap,
    plot_phase_spaces,
    plot_prefix_reconstructions,
    plot_principal_angles,
    plot_quality_fraction,
    plot_training_bands,
    save_publication_figure,
)
from .ring_sampling import run_sampling_experiment


@dataclass
class RingPipelineResults:
    sections: dict[str, Any]


def resolve_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _save(fig, run, name, config):
    saved = save_publication_figure(fig, run.paths["figures"], name, config.figures)
    plt.close(fig)
    return saved


def _base_figures(result, config):
    representative = result.runs[("noisy", 0)]
    analysis = representative.analysis
    _save(plot_dimension_curves(analysis.validation_curves, analysis.test_curves), result, "reconstruction_by_dimension", config)
    _save(plot_quality_fraction(analysis.eta_curves, threshold=config.selection.eta_threshold), result, "quality_fraction", config)
    aligned = {"True state": representative.data.test.states, **analysis.aligned_states}
    raw = {name: latent[:, :3] for name, latent in representative.evaluation.test_latents.items() if latent.shape[1] >= 3}
    _save(plot_phase_spaces(aligned, object_indices=(0, 1, 2)), result, "phase_space_aligned", config)
    _save(plot_phase_spaces(raw, object_indices=(0, 1, 2)), result, "phase_space_raw", config)
    if analysis.bases:
        _save(plot_basis_functions(analysis.bases, sample_rate=config.data.sample_rate), result, "basis_functions", config)
    if not analysis.principal_angles.empty:
        _save(plot_principal_angles(analysis.principal_angles), result, "principal_angles", config)
    for method in ("SHAPE-EDED", "SHAPE-EEDD"):
        if method not in analysis.reconstructed_series:
            continue
        reconstructions = {
            dimension: values[0].squeeze().numpy() + float(representative.data.train_mean)
            for dimension, values in analysis.reconstructed_series[method].items()
            if dimension <= 3
        }
        _save(
            plot_prefix_reconstructions(
                representative.data.test.time.numpy(),
                representative.data.test.noisy[0].squeeze().numpy(),
                reconstructions,
                method=method,
            ),
            result,
            f"prefix_reconstruction_{method.lower().replace('-', '_')}",
            config,
        )


def _sweep_figure(result, config, parameter, metric, name):
    if metric in result.summary and parameter in result.summary:
        _save(plot_metric_by_parameter(result.summary, parameter=parameter, metric=metric), result, name, config)


def run_ring_pipeline(
    config: RingStudyConfig,
    *,
    project_root: Path,
    device: torch.device | str = "cpu",
) -> RingPipelineResults:
    """Run enabled sections sequentially; no figure blocks execution."""
    config.validate()
    configure_publication_style(config.figures)
    sections: dict[str, Any] = {}
    if config.switches.base:
        sections["01"] = run_base_experiment(config, project_root=project_root, device=device)
        _base_figures(sections["01"], config)
    if config.switches.multichannel:
        sections["02"] = run_multichannel_experiment(config, project_root=project_root, device=device)
        _sweep_figure(sections["02"], config, "observed_dim", "test_error_d3", "error_by_observed_dimension")
        _sweep_figure(sections["02"], config, "observed_dim", "state_R2", "state_recovery_by_observed_dimension")
    if config.switches.noise:
        sections["03"] = run_noise_experiment(config, project_root=project_root, device=device)
        for method in ("SHAPE-EDED", "SHAPE-EEDD", "Pooled SSA", "Weighted Pooled SSA"):
            frame = sections["03"].summary
            if method in set(frame["method"]):
                _save(plot_noise_heatmap(frame, method=method, metric="series_relative_error_clean"), sections["03"], f"clean_error_heatmap_{method.lower().replace(' ', '_')}", config)
                _save(plot_noise_heatmap(frame, method=method, metric="state_R2"), sections["03"], f"state_r2_heatmap_{method.lower().replace(' ', '_')}", config)
    if config.switches.initialization:
        sections["04"] = run_initialization_experiment(config, project_root=project_root, device=device)
        _save(plot_training_bands(sections["04"].histories), sections["04"], "training_curves", config)
    if config.switches.ablation:
        sections["05"] = run_ablation_experiment(config, project_root=project_root, device=device)
        _save(plot_dimension_curves(sections["05"].analysis.validation_curves, sections["05"].analysis.test_curves), sections["05"], "ablation_reconstruction", config)
    if config.switches.sampling:
        sections["06"] = run_sampling_experiment(config, project_root=project_root, device=device)
        _save(plot_metric_by_parameter(sections["06"].errors.loc[sections["06"].errors["dimension"] == 3], parameter="sample_rate", metric="error"), sections["06"], "error_by_sample_rate", config)
        _save(plot_metric_by_parameter(sections["06"].consistency, parameter="sample_rate", metric="coordinate_NRMSE"), sections["06"], "coordinate_consistency", config)
    if config.switches.dimension_stability:
        sections["07"] = run_dimension_stability(config, project_root=project_root, device=device)
        for factor in sections["07"].summary["factor"].unique():
            subset = sections["07"].summary.loc[sections["07"].summary["factor"] == factor]
            _save(plot_metric_by_parameter(subset, parameter="factor_value", metric="selected_d"), sections["07"], f"selected_dimension_{factor}", config)
    return RingPipelineResults(sections)
