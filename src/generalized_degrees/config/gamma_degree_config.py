import torch
import numpy as np
from omegaconf import DictConfig


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_hyperparameters(cfg: DictConfig):
    """
    Get model configuration based on parsed arguments.

    Args:
        args (argparse.Namespace): Parsed arguments

    Returns:
        dict: Model configuration dictionary
    """
    tau = args.tau
    classes = args.classes
    num_classes = len(classes)

    # Calculate dimensions
    input_dim = (2 * 2 ** (tau - 1)) * num_classes
    context_dim = 2 * (2 ** (tau - 1) - 1) * num_classes + num_classes

    # Create logistic mask
    logistic_mask = [True] * (2 * 2 ** (tau - 1)) * num_classes
    for i in range(num_classes):
        logistic_mask[i] = False
        logistic_mask[i + 2 ** (tau - 1) * num_classes] = False

    config = {
        # Model architecture parameters
        "model_architecture": "RealNVP",
        "input_dimension": input_dim,
        "context_dimension": context_dim,
        "main_model_dimension_multiplier": args.main_model_dimension_multiplier,
        "main_model_hidden_dimension": args.main_model_dimension_multiplier * input_dim,
        "main_model_num_flows": args.main_model_num_flows,
        "main_model_num_hidden_layers": args.main_model_num_hidden_layers,
        "dequantizer_dimension_multiplier": args.dequantizer_dimension_multiplier,
        "dequantizer_hidden_dimension": args.dequantizer_dimension_multiplier
        * input_dim,
        "dequantizer_num_flows": args.dequantizer_num_flows,
        "dequantizer_num_hidden_layers": args.dequantizer_num_hidden_layers,
        # Context network parameters
        "context_net_multiplier": args.context_net_dimension_multiplier,  # Multiplier for context network hidden dimensions
        # Regularization parameters
        "logistic_epsilon": args.logistic_epsilon,
        "logistic_mask": logistic_mask,
        "dropout_rate": args.dropout_rate,
        "dropout_rate_classes": args.dropout_rate_classes,
        "l2_regularization": args.l2_regularization,
        # Training parameters
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "num_epochs": args.num_epochs,
        "train_fraction": args.train_fraction,
        # Data parameters
        "time_window_size": tau,
        "num_classes": num_classes,
        "class_names": classes,
        "seed": args.seed,
        "date_range": args.date_range,
        "context_date_period": args.context_date_period,
        "num_harmonics": args.num_harmonics,
    }

    return config
