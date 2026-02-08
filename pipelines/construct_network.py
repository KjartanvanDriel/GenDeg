# Standard libraries
import json
import logging
import os

import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig

from generalized_degrees.config.hydra_resolvers import get_device, register_resolvers
from generalized_degrees.config.paths import get_data_paths, get_project_name
from generalized_degrees.gamma_degree.model_manager import load_nf_model
from generalized_degrees.io.etns_data_wrapper import ETNSDataWrapper_parquet
from generalized_degrees.io.io import save_net
from generalized_degrees.network_generation.preprocess_graph import (
    preprocess_graph_general,
)
from generalized_degrees.network_generation.transition_network import (
    transition_network_basic,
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


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    """Main function to construct synthetic networks."""

    # Extract parameters from config
    tau = cfg.data.tau
    num_classes = cfg.data.num_classes
    seed = cfg.seed
    dataset = cfg.data.name
    modelId = cfg.network.modelId

    # Use network.date if specified, otherwise use start of date_range
    date = cfg.network.date if cfg.network.date is not None else cfg.data.date_range[1]

    # Context date period from model config
    context_date_period = cfg.model.context_net.date_period
    use_date_context = cfg.network.use_date_context
    delta_date = cfg.data.delta_date

    # Set random seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Set up device
    device = get_device(cfg.device)
    logger.info(f"Using device: {device}")

    # Load new_ratios if using date context for tgbl-flight
    new_ratios = None
    if (
        dataset == "tgbl-flight"
        and use_date_context
        and context_date_period is not None
    ):
        ratios_path = f"{cfg.paths.ratios}/{dataset}_{tau}_{date // delta_date - 1}_{context_date_period // delta_date if context_date_period else 0}_{delta_date}_new_ratios.json"
        with open(ratios_path) as f:
            new_ratios = {int(k): v for k, v in json.load(f).items()}

    logger.info(
        f"Running with tau={tau}, num_classes={num_classes}, date={date}, seed={seed}"
    )

    # Load training data
    wrapper = ETNSDataWrapper_parquet(*get_data_paths(cfg))
    H, links = wrapper.get_training_data_ETNs(
        date=date,
        return_links="all",
    )

    # Validate data correlation
    in_degree, out_degree = typed_degrees_general(
        links[:2, :],
        links[2:, :].t(),
        num_nodes=H.shape[0],
        num_edge_types=2**tau - 1,
        num_node_types=num_classes,
    )

    correlation = torch.corrcoef(
        torch.stack([in_degree[:, 0], H[:, 1 + num_classes * (2 ** (tau - 1) - 1)]])
    )[0, 1]
    assert correlation > 0.999999

    # Load trained model
    project_name = get_project_name(cfg)
    logger.info(f"Loading model from {project_name}")

    model, dequantizer, modelId_model, saved_cfg = load_nf_model(
        cfg, project_name, modelId=modelId, device=device
    )
    logger.info(f"Loaded model with run id={modelId_model}")

    # Get node classes from input data
    node_class = H[:, 0].long()

    # Preprocess graph data
    X_0, edge_index_0, edge_attr_0, new_index_0 = preprocess_graph_general(
        node_class,
        links,
        tau,
        num_node_types=num_classes,
        clean_pattern=False,
        num_nodes=node_class.shape[0],
    )

    # Convert tensors to appropriate types and move to device
    edge_attr_0 = edge_attr_0.to(torch.int).to(device)
    edge_index_0 = edge_index_0.to(torch.int).to(device)
    X_0 = X_0.to(torch.float32).to(device)

    # Create output directories
    output_dir = f"{cfg.paths.synthetic_networks}"
    os.makedirs(output_dir, exist_ok=True)

    # Log initial network information
    logger.info("Initial network shape:")
    logger.info("X_0\t\tedge_index_0\tedge_attr_0")
    logger.info("-----\t\t-----------\t----------")
    logger.info(f"{X_0.shape}\t{edge_index_0.shape}\t{edge_attr_0.shape}")
    logger.info("-" * 30)

    # Calculate mask for new nodes (those with no existing connections)
    new_nodes_mask = X_0[:, num_classes:].sum(dim=1) == 0

    # Calculate fraction of new nodes vs existing nodes
    num_new = new_nodes_mask.sum()
    num_existing = (~new_nodes_mask).sum()
    new_nodes_fraction = num_new / num_existing

    logger.info(f"Number of new nodes: {new_nodes_fraction.item() * 100:.1f}%")

    # Initialize node type sampler
    p_new_nodes = X_0[new_nodes_mask, :num_classes].mean(dim=0)
    model_node_types = NodeTypeSampler(num_classes, p=p_new_nodes)

    # Generate synthetic networks
    for run in range(cfg.network.num_runs):
        logger.info(f"Starting run {run}")

        # Initial transition
        X_t, edge_index_t, edge_attr_t, keep_mask_t = transition_network_basic(
            X=X_0,
            edge_index=edge_index_0,
            edge_attr=edge_attr_0,
            model=model,
            model_node_types=model_node_types,
            num_node_types=num_classes,
            num_new_nodes=int(X_0.shape[0] * 0),
            debug=True,
            date=date if use_date_context else None,
        )

        # Save initial network
        save_net(
            X_t,
            edge_index_t,
            edge_attr_t,
            keep_mask_t,
            f"{output_dir}/{project_name}_modelId={modelId_model}_r={run}_t={0}.pt",
        )

        logger.info("-" * 30)
        logger.info(
            f"Run {run}, step 0: Total nodes {X_t.shape[0]}, total edges {edge_index_t.shape[1]}"
        )

        # Subsequent transitions
        for t in torch.arange(cfg.network.num_transitions - 1) + 1:
            # Filter edges and update attributes
            attr_filter = edge_attr_t[:, 0] % 2 ** (tau - 1) > 0
            edge_index_t = edge_index_t[:, attr_filter]
            edge_attr_t = edge_attr_t[attr_filter]
            edge_attr_t[:, 0] = edge_attr_t[:, 0] % 2 ** (tau - 1)

            # Calculate number of new nodes
            if use_date_context and new_ratios is not None:
                num_new_nodes = int(
                    X_t.shape[0]
                    * new_ratios[int((date + t * delta_date) % context_date_period)]
                )
            else:
                num_new_nodes = int(X_t.shape[0] * new_nodes_fraction)

            # Perform transition
            X_t, edge_index_t, edge_attr_t, keep_mask_t = transition_network_basic(
                X=X_t,
                edge_index=edge_index_t,
                edge_attr=edge_attr_t,
                model=model,
                model_node_types=model_node_types,
                num_node_types=num_classes,
                num_new_nodes=num_new_nodes,
                debug=True,
                date=date + t * delta_date if use_date_context else None,
            )

            # Save network
            save_net(
                X_t,
                edge_index_t,
                edge_attr_t,
                keep_mask_t,
                f"{output_dir}/{project_name}_modelId={modelId_model}_r={run}_t={t}.pt",
            )

            logger.info("-" * 30)
            logger.info(
                f"Run {run}, step {t}: Total nodes {X_t.shape[0]}, total edges {edge_index_t.shape[1]}"
            )
            logger.info(f"Date: {date + t * delta_date if use_date_context else None}")


if __name__ == "__main__":
    main()
