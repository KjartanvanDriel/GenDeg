"""
Custom OmegaConf resolvers for Hydra configuration.

These resolvers compute derived values that depend on tau and num_classes.
Import this module before initializing Hydra to register the resolvers.
"""

import torch
from omegaconf import OmegaConf


def get_device(device_config: str) -> torch.device:
    """
    Resolve device configuration to a torch.device.

    Args:
        device_config: One of "auto", "cuda", "cpu"

    Returns:
        torch.device for the specified configuration
    """
    if device_config == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_config)


def register_resolvers():
    """Register all custom resolvers for the temporal patterns config."""

    # input_dim = (2 * 2 ** (tau - 1)) * num_classes
    OmegaConf.register_new_resolver(
        "input_dim",
        lambda tau, num_classes: (2 * 2 ** (tau - 1)) * num_classes,
        replace=True,
    )

    # context_dim = 2 * (2 ** (tau - 1) - 1) * num_classes + num_classes
    OmegaConf.register_new_resolver(
        "context_dim",
        lambda tau, num_classes: 2 * (2 ** (tau - 1) - 1) * num_classes + num_classes,
        replace=True,
    )

    # Multiplication
    OmegaConf.register_new_resolver(
        "mul",
        lambda a, b: a * b,
        replace=True,
    )

    # len() for lists
    OmegaConf.register_new_resolver(
        "len",
        lambda x: len(x) if x else 0,
        replace=True,
    )
