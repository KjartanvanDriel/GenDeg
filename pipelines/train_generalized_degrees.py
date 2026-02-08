# %%
import logging
import warnings

# Suppress pydantic warnings from wandb
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

import wandb

logger = logging.getLogger(__name__)
from generalized_degrees.config.hydra_resolvers import get_device, register_resolvers
from generalized_degrees.config.paths import get_data_paths, get_project_name
from generalized_degrees.gamma_degree.etns_preprocess import (
    create_train_test_datasets,
    prepare_data,
)
from generalized_degrees.gamma_degree.loss import compute_loss
from generalized_degrees.gamma_degree.model_manager import create_models, save_nf_model
from generalized_degrees.gamma_degree.train_dequantizer import train_models_dequantizer
from generalized_degrees.io.etns_data_wrapper import ETNSDataWrapper_parquet

# Register custom resolvers before Hydra initializes
register_resolvers()


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def train(cfg: DictConfig):
    # Set up random seeds for reproducibility
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # Set up device
    device = get_device(cfg.device)
    logger.info(f"Using device: {device}")

    use_date_in_context = cfg.model.context_net.date_period is not None

    logger.info(
        f"Running with tau={cfg.data.tau}, classes={list(cfg.data.classes)}, "
        f"date_range={list(cfg.data.date_range)}, seed={cfg.seed}"
    )
    logger.info(f"Total feature dimension: {2 * (2**cfg.data.tau - 1) * cfg.data.num_classes + 1}")

    # Load data
    wrapper = ETNSDataWrapper_parquet(*get_data_paths(cfg))
    n_alpha_beta, links = wrapper.get_training_data_ETNs(
        date=list(cfg.data.date_range),
        return_links=True,
        return_node_date=use_date_in_context,
    )

    # Prepare the data
    X, context = prepare_data(
        n_alpha_beta,
        cfg.data.tau,
        cfg.data.num_classes,
        dataset=cfg.data.name,
        use_date_in_context=use_date_in_context,
    )

    # ===== INITIALIZATION =====
    # Set up wandb
    project_name = get_project_name(cfg)

    if cfg.logging.wandb.enabled:
        wandb.init(
            project=project_name,
            config=OmegaConf.to_container(cfg, resolve=True),
            entity=cfg.logging.wandb.entity,
        )
    else:
        wandb.init(mode="disabled")

    # Create train and test datasets
    train_dataset, test_dataset = create_train_test_datasets(
        X, context, train_fraction=cfg.train.train_fraction, device=device
    )
    # Data is already in memory, so num_workers adds multiprocessing overhead without benefit
    # pin_memory speeds up CPU->GPU transfer on CUDA
    use_pin_memory = device.type == "cuda"
    train_dataloader = DataLoader(
        train_dataset, batch_size=cfg.train.batch_size, shuffle=True, pin_memory=use_pin_memory
    )
    test_dataloader = DataLoader(
        test_dataset, batch_size=cfg.train.batch_size, shuffle=False, pin_memory=use_pin_memory
    )

    # ===== TRAINING =====
    # Create models and move to device
    model, dequantizer = create_models(cfg)
    model = model.to(device)
    dequantizer = dequantizer.to(device)

    # Define loss function
    def compute_loss_wrapper(x_data, c_data, model, dequantizer):
        return compute_loss(
            x_data,
            c_data,
            model,
            dequantizer,
            cfg.data.num_classes,
            use_date_in_context=use_date_in_context,
        )

    # Train models
    model, dequantizer, losses = train_models_dequantizer(
        model,
        dequantizer,
        wandb,
        train_dataloader,
        test_dataloader,
        cfg=cfg,
        compute_loss_fn=compute_loss_wrapper,
        device=device,
    )

    # ===== SAVE MODEL =====
    save_nf_model(cfg, project_name, wandb.run.id, model, dequantizer)

    wandb.finish()


if __name__ == "__main__":
    train()
