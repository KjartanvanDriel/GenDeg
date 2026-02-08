from pathlib import Path

from omegaconf import DictConfig

"""
Path utilities for Hydra configuration.

Provides functions to construct file paths from config values.
"""


def get_latest_modelId(
    project_name: str,
    folder: str,
) -> str:
    models_dir = Path(folder)

    # Find most recent config file for this project
    config_files = list(models_dir.glob(f"{project_name}_*"))
    if not config_files:
        raise ValueError(f"No saved models found for project={project_name}")

    # Sort by modification time, get most recent
    latest_config = max(config_files, key=lambda p: p.stat().st_mtime)
    parameters = {
        kv[0]: kv[-1] for kv in [kv.split("=") for kv in latest_config.stem.split("_")]
    }
    modelId = parameters.get("modelId")

    if modelId is None:
        raise ValueError(f"No modelId found for project={project_name}")

    return modelId


def get_data_paths(cfg: DictConfig) -> tuple[str, str]:
    """
    Get weights and nodes parquet paths from config.

    Args:
        cfg: Hydra configuration object

    Returns:
        Tuple of (links_pivot_path, links_path)
    """
    base = f"{cfg.paths.data_root}/{cfg.paths.datasets[cfg.data.name]}/{cfg.paths.etns_output}"
    return (
        f"{base}/links_pivot_{cfg.data.tau}_{cfg.data.num_classes}.parquet",
        f"{base}/links_{cfg.data.tau}_{cfg.data.num_classes}.parquet",
    )


def get_project_name(
    cfg=None,
    dataset=None,
    tau=None,
    num_classes=None,
    context_date_period=None,
):
    """
    Construct project name from a config object, or from direct arguments.

    Args:
        cfg: DictConfig (optional), or...
        name: dataset name (str, optional)
        tau: tau value (optional)
        num_classes: number of classes (optional)
        context_date_period: context_net.date_period value (optional)

    Returns:
        Project name string
    """

    # Allow calling like: get_project_name(cfg), or get_project_name(name, tau, ...)
    if isinstance(cfg, DictConfig):
        # Extract values from config
        dataset = cfg.data.name
        tau = getattr(cfg.data, "tau", None)
        num_classes = getattr(cfg.data, "num_classes", None)
        # context net config may be missing
        context_date_period = getattr(cfg.model, "context_net", None) and getattr(
            cfg.model.context_net, "date_period", None
        )
    elif cfg is not None:
        # If someone passes unpacked arguments instead of kwargs, allow: get_project_name(name, tau=3,...)
        if dataset is None:
            dataset = cfg
        # All others come from keyword args

    parts = [f"{dataset}"]

    if tau is not None:
        parts.append(f"_tau={tau}")

    # if num_classes is not None:
    #    parts.append(f"__num_classes_{num_classes}")

    # if context_date_period is not None:
    #    parts.append(f"__cptw_{context_date_period}")

    return "".join(parts)
