# Standard libraries
import logging
import os
import pickle

import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig
from tqdm import tqdm

from generalized_degrees.config.hydra_resolvers import get_device, register_resolvers
from generalized_degrees.config.paths import get_data_paths, get_project_name
from generalized_degrees.gamma_degree.model_manager import load_nf_model
from generalized_degrees.io.etns_data_wrapper import ETNSDataWrapper_parquet
from generalized_degrees.network_generation.preprocess_graph import (
    preprocess_graph_general,
)
from generalized_degrees.network_generation.transition_dynamics import (
    node_transition_general,
)
from generalized_degrees.network_generation.transition_network import (
    death_criteria_n_general,
    get_slices,
    typed_degrees_general,
)

logger = logging.getLogger(__name__)

# Register custom resolvers before Hydra initializes
register_resolvers()


class NodeTypeSampler:
    """Sampler for node types based on probability distribution."""

    def __init__(self, n_classes, p=None):
        self.n_classes = n_classes
        if p is None:
            self.p = torch.ones(n_classes) / n_classes
        else:
            self.p = p

    def sample(self, num_new_nodes):
        return nn.functional.one_hot(
            torch.multinomial(self.p, num_new_nodes, replacement=True), self.n_classes
        )


def compute_reference_death_rates(
    wrapper: ETNSDataWrapper_parquet,
    date: int,
    tau: int,
    num_classes: int,
    device: torch.device = None,
):
    """
    Compute death rates from reference data.

    Returns:
        in_degree_prev: Previous in-degrees
        out_degree_prev: Previous out-degrees
        kept_reference: Boolean mask of nodes that survived
    """
    H_ref, links = wrapper.get_training_data_ETNs(date=date, return_links="all")
    H_ref = H_ref.to(device)
    links = links.to(device)
    # Compute previous edge types (divide by 2)
    links_prev = links.clone()
    links_prev[2, :] = links_prev[2, :] // 2
    links_prev = links_prev[:, links_prev[2, :] > 0]

    # Compute current edge types (mod 2^(tau-1))
    links_current = links.clone()
    links_current[2, :] = links_current[2, :] % (2 ** (tau - 1))
    links_current = links_current[:, links_current[2, :] > 0]

    # Compute degrees for previous time step
    in_degree_prev, out_degree_prev = typed_degrees_general(
        links_prev[:2, :],
        links_prev[2:, :].t(),
        num_edge_types=2**tau - 1,
        num_node_types=num_classes,
    )

    # Compute degrees for current time step
    in_degree_current, out_degree_current = typed_degrees_general(
        links_current[:2, :],
        links_current[2:, :].t(),
        num_nodes=H_ref.shape[0],
        num_edge_types=2**tau - 1,
        num_node_types=num_classes,
    )

    # Nodes that have activity in current period are "kept"
    kept_reference = (in_degree_current.sum(dim=1) > 0) | (
        out_degree_current.sum(dim=1) > 0
    )

    return in_degree_prev, out_degree_prev, kept_reference


def compute_synthetic_death_rates(
    cfg: DictConfig,
    wrapper: ETNSDataWrapper_parquet,
    model,
    date: int,
    tau: int,
    num_classes: int,
    num_forecasts: int = 3,
    device: torch.device = None,
):
    """
    Compute death rates from synthetic model.

    Returns:
        X_t: Node features at t=0
        kept_t: Boolean mask of nodes kept at t=0
    """

    if device is None:
        device = next(model.parameters()).device



    # Get context settings
    context_date_period = cfg.model.context_net.date_period
    return_date = context_date_period is not None

    # Load training data
    H, links = wrapper.get_training_data_ETNs(
        date=date,
        return_links="all",
        return_node_date=return_date,
        tensorized=False if return_date else True,
    )
    H = H.to(device)
    links = links.to(device)
    # Handle date grouping for tgbl-flight style datasets
    if return_date:
        import polars as pl

        H_groups = (
            H.with_columns(pl.col("date").mod(context_date_period).alias("date_group"))
            .collect()
            .partition_by("date_group")
        )
        # Take first group for now
        first_group = H_groups[0]
        device = next(model.parameters()).device
        H = torch.tensor(
            first_group.select(
                pl.all().exclude("date", "node_attr", "date_group")
            ).to_numpy(),
            dtype=torch.float32,
            device=device,
        )

    # Preprocess graph
    initial, edge_index, edge_attr, new_index = preprocess_graph_general(
        H[:, int(return_date)].long() if return_date else H[:, 0].long(),
        links,
        tau,
        num_node_types=num_classes,
        clean_pattern=False,
        num_nodes=H.shape[0],
        #device=device,
    )
    initial = initial.to(device)

    if return_date:
        initial = torch.cat(
            [
                torch.ones(initial.shape[0], 1, device=device, dtype=initial.dtype)
                * date,
                initial,
            ],
            dim=1,
        )

    # Initialize
    N = initial.shape[0]
    X_t = {0: initial}
    kept_t = {}

    # Setup node type sampler
    p_new_nodes = initial[initial[:, num_classes:].sum(dim=1) != 0, :num_classes].mean(
        dim=0
    )
    model_node_types = NodeTypeSampler(num_classes, p=p_new_nodes)

    # Calculate new node ratio
    exiting_nodes = death_criteria_n_general(
        initial, tau, num_classes, return_date
    ).sum()
    new_nodes_ratio = exiting_nodes / (N - exiting_nodes)

    logger.info(f"Initial new nodes ratio: {new_nodes_ratio:.4f}")

    # Forecast loop
    for t in tqdm(range(num_forecasts), desc="Forecasting"):
        X = X_t[t].clone()
        N = X.shape[0]

        # Add new nodes for t > 0
        if t > 0:
            num_new_nodes = int(X.shape[0] * new_nodes_ratio)
            X = torch.cat(
                [
                    X,
                    torch.zeros(
                        num_new_nodes, X.shape[1], device=device, dtype=X.dtype
                    ),
                ]
            )
            X[-num_new_nodes:, int(return_date) : int(return_date) + num_classes] = (
                model_node_types.sample(num_new_nodes).to(device)
            )
            if return_date:
                X[:, 0] = torch.ones(X.shape[0], device=device, dtype=X.dtype) * (
                    date + t
                )

        # Get slices
        (
            X_date,
            X_node_types,
            X_in_prev,
            X_in_now,
            X_in_now_beta,
            X_in_now_alpha,
            X_out_prev,
            X_out_now,
            X_out_now_beta,
            X_out_now_alpha,
        ) = get_slices(X, tau, num_classes, return_date=return_date)

        # Build context
        context = torch.cat(
            [
                X_date
                if return_date
                else torch.zeros(
                    (X_node_types.size(0), 0), device=device, dtype=X.dtype
                ),
                X_node_types,
                X_in_prev / 8,
                X_out_prev / 8,
            ],
            dim=1,
        )

        # Sample from model
        alpha_beta = model.sample(context.shape[0], context)

        # Define slices of alpha_beta
        beta_in = alpha_beta[:, :num_classes]
        alpha_in = alpha_beta[:, num_classes : num_classes * 2 ** (tau - 1)]
        beta_out = alpha_beta[
            :, num_classes * 2 ** (tau - 1) : num_classes * (2 ** (tau - 1) + 1)
        ]
        alpha_out = alpha_beta[:, num_classes * (2 ** (tau - 1) + 1) :]

        # Update X
        X_in_now_beta[:] = torch.log((beta_in.exp() - 1).floor() + 1)
        X_in_now_alpha[:] = torch.log((torch.exp(X_in_prev) * alpha_in).floor() + 1)
        X_out_now_beta[:] = torch.log((beta_out.exp() - 1).floor() + 1)
        X_out_now_alpha[:] = torch.log((torch.exp(X_out_prev) * alpha_out).floor() + 1)

        # Transition
        X_in_new, X_out_new = node_transition_general(
            X_in_prev,
            X_in_now_beta,
            X_in_now_alpha,
            X_out_prev,
            X_out_now_beta,
            X_out_now_alpha,
            num_classes,
            tau,
        )

        X_in_prev[:] = X_in_new
        X_out_prev[:] = X_out_new

        # Identify dead nodes
        dead_nodes = (X_in_new.sum(dim=-1) == 0) & (X_out_new.sum(dim=-1) == 0)
        logger.info(f"Step {t}: {dead_nodes.sum() / N:.2%} dead nodes")

        X = X[~dead_nodes]
        X_t[t + 1] = X
        kept_t[t] = ~dead_nodes

    return X_t[0], kept_t[0]


def compute_death_rates_main(cfg: DictConfig):
    """Compute and save death rates for the main figure."""

    # Extract parameters
    tau = cfg.data.tau
    num_classes = cfg.data.num_classes
    dataset = cfg.data.name
    modelId = cfg.network.modelId
    date = cfg.network.date if cfg.network.date is not None else cfg.data.date_range[1]
    num_forecasts = cfg.get("death_rates", {}).get("num_forecasts", 3)
    # Set seeds
    seed = cfg.seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Set up device
    device = get_device(cfg.device)
    logger.info(f"Using device: {device}")

    logger.info(f"Computing death rates for {dataset}, tau={tau}, date={date}")

    # Load data wrapper
    wrapper = ETNSDataWrapper_parquet(*get_data_paths(cfg))

    # Compute reference death rates
    logger.info("Computing reference death rates...")
    in_degree_prev, out_degree_prev, kept_reference = compute_reference_death_rates(
        wrapper, date, tau, num_classes
    )

    # Load model
    project_name = get_project_name(cfg)
    logger.info(f"Loading model from {project_name}")
    model, dequantizer, modelId_model, saved_cfg = load_nf_model(
        cfg, project_name, modelId=modelId, device=device
    )
    logger.info(f"Loaded model with run id={modelId_model}")

    # Compute synthetic death rates
    logger.info("Computing synthetic death rates...")
    X_t, kept_t = compute_synthetic_death_rates(
        cfg, wrapper, model, date, tau, num_classes, num_forecasts
    )

    # Prepare output data
    data_dict = {
        "in_degree_prev": in_degree_prev.cpu().numpy(),
        "out_degree_prev": out_degree_prev.cpu().numpy(),
        "kept_reference": kept_reference.cpu().numpy(),
        "X_t": X_t.detach().cpu().numpy(),
        "kept_t": kept_t.detach().cpu().numpy(),
    }

    # Save data
    output_dir = cfg.paths.death_rates
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/death_rates_{project_name}.pkl"

    with open(output_path, "wb") as f:
        pickle.dump(data_dict, f)

    logger.info(f"Saved death rates to {output_path}")
    logger.info(f"  in_degree_prev shape: {in_degree_prev.shape}")
    logger.info(f"  out_degree_prev shape: {out_degree_prev.shape}")
    logger.info(f"  kept_reference shape: {kept_reference.shape}")
    logger.info(f"  X_t shape: {X_t.shape}")
    logger.info(f"  kept_t shape: {kept_t.shape}")


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
def main(cfg: DictConfig):
    compute_death_rates_main(cfg)


if __name__ == "__main__":
    main()
