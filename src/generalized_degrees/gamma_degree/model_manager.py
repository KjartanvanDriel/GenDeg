from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from generalized_degrees.config.paths import get_latest_modelId
from generalized_degrees.gamma_degree.layers.context_net import ContextNet
from generalized_degrees.gamma_degree.layers.realnvp import RealNVP


def compute_logistic_mask(tau: int, num_classes: int) -> list[bool]:
    """
    Compute the logistic mask for the RealNVP model.

    The mask determines which dimensions use logistic transformation.
    Positions corresponding to class features are False (no logistic transform).

    Args:
        tau: Time window size
        num_classes: Number of node classes

    Returns:
        Boolean mask list
    """
    mask = [True] * (2 * 2 ** (tau - 1)) * num_classes
    for i in range(num_classes):
        mask[i] = False
        mask[i + 2 ** (tau - 1) * num_classes] = False
    return mask


def create_models(cfg: DictConfig):
    """
    Create the main model and dequantizer.

    Args:
        cfg: Hydra DictConfig object

    Returns:
        tuple: (model, dequantizer)
    """
    tau = cfg.data.tau
    num_classes = cfg.data.num_classes

    # Model architecture
    input_dim = cfg.model.main_model.input_dimension
    context_dim = cfg.model.main_model.context_dimension

    # Context network parameters
    context_net_multiplier = cfg.model.context_net.dimension_multiplier
    context_date_period = cfg.model.context_net.date_period
    num_harmonics = cfg.model.context_net.num_harmonics

    if context_date_period is not None:
        context_dim += 1

    # Compute logistic mask from data parameters
    logistic_mask = compute_logistic_mask(tau, num_classes)

    # Create main model
    model = RealNVP(
        input_dim,
        cfg.model.main_model.hidden_dimension,
        cfg.model.main_model.num_flows,
        context_features=context_net_multiplier * context_dim,
        n_hidden_layers=cfg.model.main_model.num_hidden_layers,
        dropout=cfg.model.main_model.dropout_rate,
        logistic=True,
        logistic_epsilon=cfg.model.main_model.logistic_epsilon,
        logistic_mask=logistic_mask,
        context_net=ContextNet(
            context_dim,
            context_dim,
            num_classes,
            context_net_multiplier,
            cfg.model.context_net.dropout_rate_classes,
            context_date_period,
            num_harmonics,
        ),
    )

    # Create dequantizer model
    dequantizer = RealNVP(
        input_dim,
        cfg.model.dequantizer.hidden_dimension,
        cfg.model.dequantizer.num_flows,
        context_features=context_net_multiplier * (context_dim + input_dim),
        n_hidden_layers=cfg.model.dequantizer.num_hidden_layers,
        dropout=cfg.model.main_model.dropout_rate,
        logistic=True,
        logistic_epsilon=cfg.model.main_model.logistic_epsilon,
        batch_norm=False,
        context_net=ContextNet(
            context_dim + input_dim,
            (context_dim + input_dim),
            num_classes,
            context_net_multiplier,
            cfg.model.context_net.dropout_rate_classes,
            context_date_period,
            num_harmonics,
        ),
    )

    return model, dequantizer


def _get_model_paths(
    models_dir: str, project_name: str, modelId: str
) -> dict[str, Path]:
    """Get paths for model files."""
    base = Path(models_dir)
    prefix = f"{project_name}_modelId={modelId}"
    return {
        "model": base / f"{prefix}_model.pth",
        "dequantizer": base / f"{prefix}_dequantizer.pth",
        "config": base / f"{prefix}.yaml",
    }


def save_nf_model(
    cfg: DictConfig,
    project_name: str,
    modelId: str,
    model: RealNVP,
    dequantizer: RealNVP,
):
    """
    Save model weights and config.

    Args:
        cfg: Hydra DictConfig object
        project_name: Name of the wandb project
        modelId: Unique run identifier
        model: Trained main model
        dequantizer: Trained dequantizer model
    """
    paths = _get_model_paths(cfg.paths.models, project_name, modelId)

    # Ensure directory exists
    paths["model"].parent.mkdir(parents=True, exist_ok=True)

    # Save model weights
    torch.save(model.state_dict(), paths["model"])
    torch.save(dequantizer.state_dict(), paths["dequantizer"])

    # Save config as YAML
    OmegaConf.save(cfg, paths["config"])


def load_nf_model(
    cfg: DictConfig,
    project_name: str,
    modelId: str | None = None,
    device: torch.device | None = None,
):
    """
    Load a saved model and dequantizer.

    Args:
        cfg: Hydra DictConfig object (used for paths.models)
        project_name: Name of the wandb project
        modelId: Unique run identifier. If None, loads the most recent model.
        device: torch.device to move models to. If None, models remain on CPU.

    Returns:
        tuple: (model, dequantizer, modelId, saved_cfg)
    """
    models_dir = Path(cfg.paths.models)

    if modelId is None:
        modelId = get_latest_modelId(project_name, folder=str(models_dir))

    paths = _get_model_paths(str(models_dir), project_name, modelId)

    if not paths["config"].exists():
        raise ValueError(
            f"No config found for project={project_name}, modelId={modelId}"
        )

    # Load config
    saved_cfg = OmegaConf.load(paths["config"])

    # Create models from saved config
    model, dequantizer = create_models(saved_cfg)

    # Load state dicts
    model.load_state_dict(torch.load(paths["model"], weights_only=True))
    dequantizer.load_state_dict(torch.load(paths["dequantizer"], weights_only=True))

    # Move models to device if specified
    if device is not None:
        model = model.to(device)
        dequantizer = dequantizer.to(device)

    return model, dequantizer, modelId, saved_cfg
