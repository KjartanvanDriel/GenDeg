import logging

import torch
import torch.nn.functional as F
from schedulefree import AdamWScheduleFree
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


def gumbel_softmax_sample(logits, T=1.0, hard=False):
    gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits)))
    y = (logits + gumbel_noise) / T
    y = F.softmax(y, dim=-1)

    if hard:
        _, inds = y.max(dim=-1)
        y_hard = torch.zeros_like(y).scatter_(-1, inds.unsqueeze(-1), 1.0)
        y = y_hard.detach() - y.detach() + y
    return y


def predict_labels(
    pi_net,
    edge_index,
    z,
    A,
    num_classes,
    batch_size,
    T=1.0,
    use_gumbel=True,
    hard_gumbel=False,
):
    logits = pi_net(z)  # [E, K]

    if use_gumbel:
        q = gumbel_softmax_sample(logits, T=T, hard=hard_gumbel)  # [E, K]
    else:
        q = F.softmax(logits / T, dim=-1)  # [E, K]

    dst = edge_index[1]  # [E]
    # d_i^gamma = sum_j q_{ij}^gamma
    dst_expanded = dst.unsqueeze(-1).expand_as(q)
    d = torch.zeros(batch_size, q.shape[1], dtype=q.dtype, device=q.device).scatter_add_(
        0, dst_expanded, q
    )  # [N, K]
    # r_i^gamma = sum_j A_{ij} * q_{ij}^gamma
    A_expanded = A.view(-1, 1)  # [E, 1]
    r = torch.zeros(batch_size, q.shape[1], dtype=q.dtype, device=q.device).scatter_add_(
        0, dst_expanded, q * A_expanded
    )  # [N, K]
    return q, d, r


def fixed_count_label_loss(
    q,
    d,
    r,
    edge_index,
    batch_size,
    eps=1e-8,
    entropy_penalty_weight=0.0,
):
    dst = edge_index[1]  # [E]

    d_clamped = d.clamp_min(eps)
    r_clamped = r.clamp_min(eps)
    dr_clamped = (d - r).clamp_min(eps)

    log_binom = (
        torch.lgamma(d_clamped + 1.0)
        - torch.lgamma(r_clamped + 1.0)
        - torch.lgamma(dr_clamped + 1.0)
    )  # [N, K]

    q_clamped = q.clamp_min(eps)
    entropy_per_edge = -(q_clamped * torch.log(q_clamped)).sum(dim=1)
    entropy_per_node = torch.zeros(
        batch_size, dtype=entropy_per_edge.dtype, device=entropy_per_edge.device
    ).scatter_add_(0, dst, entropy_per_edge)

    loss_per_node = log_binom.sum(dim=-1) - entropy_per_node

    total_loss = loss_per_node.mean()

    return total_loss, {
        "q": q,
        "d": d,
        "r": r,
        "entropy": entropy_per_node.mean(),
    }


# First generalize the function below to handle arbtriry scaling
# Then we add a training loop without a dequantizer
def train_models_dequantizer_edge_partition(
    model,
    dequantizer,
    pi_net,
    wandb,
    dataloader,
    test_dataset,
    config=None,
    compute_loss_fn=None,
):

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
        list(model.parameters())
        + list(dequantizer.parameters())
        + list(pi_net.parameters()),
        lr=LEARNING_RATE,
        weight_decay=L2_REG,
    )
    # optimizer = torch.optim.Adam(
    #    list(model.parameters()) + list(dequantizer.parameters()),
    #    lr=LEARNING_RATE,
    #    weight_decay=L2_REG,
    # )

    # Training loop
    model.train()
    dequantizer.train()
    pi_net.train()
    optimizer.train()

    losses = []
    nf_losses = []
    pi_losses = []
    all_losses = []
    num_epochs = config["num_epochs"]

    bar = tqdm(range(num_epochs))

    for epoch in bar:

        config["T"] = config["T"] * config["T_alpha"]
        # Training
        model.train()
        epoch_loss = 0
        for batch_idx, d_batch in enumerate(dataloader):
            optimizer.zero_grad()
            nf_loss, pi_loss = compute_loss(d_batch, model, dequantizer, config["T"])
            nf_loss = nf_loss.mean()
            pi_loss = pi_loss.mean()

            loss = nf_loss + pi_loss

            bar.set_description(f"Train Loss: {loss.item():.4f}")
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            losses.append(loss.item())
            nf_losses.append(nf_loss.item())
            pi_losses.append(pi_loss.item())
            all_losses.append(loss.item())
        avg_train_loss = epoch_loss / len(dataloader)

        # Evaluation on test set
        model.eval()
        dequantizer.eval()
        pi_net.eval()
        test_nf_loss = 0
        test_pi_loss = 0
        # test_dataloader = DataLoader(
        #    test_dataset, batch_size=config["batch_size"], shuffle=False
        # )
        with torch.no_grad():
            for d_test in test_dataset:
                nf_loss, pi_loss = compute_loss(d_test, model, dequantizer, config["T"])
                nf_loss = nf_loss.mean()
                pi_loss = pi_loss.mean()
                test_nf_loss += nf_loss.item()
                test_pi_loss += pi_loss.item()

        avg_test_nf_loss = test_nf_loss / len(test_dataset)
        avg_test_pi_loss = test_pi_loss / len(test_dataset)

        avg_test_loss = avg_test_nf_loss + avg_test_pi_loss

        # Log metrics to wandb
        wandb.log(
            {
                "train_loss": avg_train_loss,
                "test_nf_loss": avg_test_nf_loss,
                "test_pi_loss": avg_test_pi_loss,
                "test_loss": avg_test_loss,
                "epoch": epoch,
            }
        )

        if epoch % 1 == 0:
            bar.set_description(
                f"Train Loss: {avg_train_loss:.4f}, Test NF Loss: {avg_test_nf_loss:.4f}, Test PI Loss: {avg_test_pi_loss:.4f}, Test Loss: {avg_test_loss:.4f}"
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
