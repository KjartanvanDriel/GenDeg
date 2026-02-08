import logging
import time

import torch
from omegaconf import DictConfig
from schedulefree import AdamWScheduleFree
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


def train_models_dequantizer(
    model,
    dequantizer,
    wandb,
    train_dataloader,
    test_dataloader,
    cfg: DictConfig,
    compute_loss_fn=None,
    device=None,
):
    """
    Train the main model and dequantizer together.

    Args:
        model: Main RealNVP model
        dequantizer: Dequantizer RealNVP model
        wandb: Weights & Biases instance for logging
        dataloader: Training data loader
        test_dataset: Test dataset for evaluation
        cfg: Hydra DictConfig object
        compute_loss_fn: Optional custom loss function
        device: torch.device to use for training (default: CPU)
    """
    if device is None:
        device = torch.device("cpu")
        logger.warning(f"Using device: {device}")
    if compute_loss_fn is None:

        def compute_loss(x, c, model, dequantizer):
            def scaling_function(x, c):
                return torch.ones_like(x)

            c_dequantizer = torch.cat([c, x], dim=-1)
            normal_samples = torch.randn_like(x)
            x_dequantized, log_prob_dequantizer = dequantizer.inverse(
                normal_samples, c_dequantizer
            )

            dequantizer_scaling = scaling_function(x, c)

            x_dequantized = x_dequantized * dequantizer_scaling

            loss = -model.log_prob(x + x_dequantized, context=c) + log_prob_dequantizer

            return loss

    else:
        compute_loss = compute_loss_fn

    # Create the optimizer
    optimizer = AdamWScheduleFree(
        list(model.parameters()) + list(dequantizer.parameters()),
        lr=cfg.train.learning_rate,
        weight_decay=cfg.model.l2_regularization,
    )

    # Training loop
    model.train()
    dequantizer.train()
    optimizer.train()
    losses = []
    all_losses = []

    bar = tqdm(range(cfg.train.num_epochs))

    for epoch in bar:
        epoch_start = time.perf_counter()

        # Training
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        for batch_idx, d_batch in enumerate(train_dataloader):
            optimizer.zero_grad()
            loss = compute_loss(*(t.to(device) for t in d_batch), model, dequantizer).mean()

            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach()  # Accumulate on GPU without sync
            num_batches += 1

        # Single sync point per epoch
        avg_train_loss = (epoch_loss / num_batches).item()
        losses.append(avg_train_loss)
        all_losses.append(avg_train_loss)

        # Evaluation on test set
        model.eval()
        dequantizer.eval()
        test_loss = 0.0
        num_test_batches = 0
        with torch.no_grad():
            for d_test in test_dataloader:
                test_loss += compute_loss(*(t.to(device) for t in d_test), model, dequantizer).mean()
                num_test_batches += 1

        # Single sync point for test loss
        avg_test_loss = (test_loss / num_test_batches).item()

        epoch_time = time.perf_counter() - epoch_start

        # Log metrics to wandb
        wandb.log(
            {"train_loss": avg_train_loss, "test_loss": avg_test_loss, "epoch": epoch, "epoch_time": epoch_time}
        )

        bar.set_description(
            f"Loss: {avg_train_loss:.4f}/{avg_test_loss:.4f}, {epoch_time:.2f}s/epoch"
        )

    return model, dequantizer, all_losses


def train_model(
    model, wandb, dataloader, test_dataset, config=None, compute_loss_fn=None
):

    if compute_loss_fn is None:

        def compute_loss(x):
            return -model.log_prob(x)

    else:
        compute_loss = compute_loss_fn

    # Use config if provided, otherwise fall back to wandb.config for backward compatibility
    if config is None:
        config = wandb.config
        # Map old parameter names to new ones for backward compatibility
        param_mapping = {
            "l2_reg": "l2_regularization",
        }
        # Create a config dict with mapped parameters
        config_dict = {}
        for key, value in config.items():
            config_dict[param_mapping.get(key, key)] = value
        config = config_dict

    # Create the optimizer
    LEARNING_RATE = config["learning_rate"]
    L2_REG = config["l2_regularization"]

    optimizer = AdamWScheduleFree(
        list(model.parameters()), lr=LEARNING_RATE, weight_decay=L2_REG
    )
    # optimizer = torch.optim.Adam(
    #    list(model.parameters()), lr=LEARNING_RATE, weight_decay=L2_REG
    # )

    # Training loop
    model.train()
    optimizer.train()
    losses = []
    all_losses = []
    num_epochs = config["num_epochs"]

    for epoch in range(num_epochs):
        # Training
        model.train()
        epoch_loss = 0
        for batch_idx, d_batch in enumerate(dataloader):
            optimizer.zero_grad()
            loss = compute_loss(*d_batch).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            losses.append(loss.item())
            all_losses.append(loss.item())
        avg_train_loss = epoch_loss / len(dataloader)

        # Evaluation on test set
        model.eval()
        test_loss = 0
        test_dataloader = DataLoader(
            test_dataset, batch_size=config["batch_size"], shuffle=False
        )
        with torch.no_grad():
            for x_test, c_test in test_dataloader:
                test_loss += compute_loss(x_test, c_test).mean().item()

        avg_test_loss = test_loss / len(test_dataloader)

        # Log metrics to wandb
        wandb.log(
            {"train_loss": avg_train_loss, "test_loss": avg_test_loss, "epoch": epoch}
        )

        if epoch % 1 == 0:
            logger.info(
                f"Epoch {epoch}, Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}"
            )

    return model, all_losses
