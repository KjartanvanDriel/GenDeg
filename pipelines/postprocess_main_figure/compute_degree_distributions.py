# Standard libraries
import logging
import os
import pickle

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from generalized_degrees.config.hydra_resolvers import register_resolvers
from generalized_degrees.config.paths import get_data_paths, get_project_name
from generalized_degrees.io.etns_data_wrapper import ETNSDataWrapper_parquet
from generalized_degrees.io.io import load_net
from generalized_degrees.network_generation.transition_network import (
    get_slices,
    typed_degrees_general,
)

logger = logging.getLogger(__name__)

# Register custom resolvers before Hydra initializes
register_resolvers()


def find_latest_synthetic_network(
    synthetic_net_folder: str, project_name: str, t: int = 0, r: int = 0
):
    """
    Find the latest synthetic network file for a given project.

    Returns the path to the synthetic network file.
    """
    # List all files in the folder
    if not os.path.exists(synthetic_net_folder):
        raise FileNotFoundError(
            f"Synthetic network folder not found: {synthetic_net_folder}"
        )

    files = os.listdir(synthetic_net_folder)

    # Filter files matching the project name pattern
    matching_files = [
        f
        for f in files
        if f.startswith(project_name) and f"_t={t}.pt" in f and f"_r={r}_" in f
    ]

    if not matching_files:
        raise FileNotFoundError(
            f"No synthetic network files found for project={project_name}, t={t}, r={r}"
        )

    # Get the most recent file
    latest_file = max(
        matching_files,
        key=lambda f: os.path.getmtime(os.path.join(synthetic_net_folder, f)),
    )

    return os.path.join(synthetic_net_folder, latest_file)


def compute_degree_distributions_data(
    cfg: DictConfig,
    wrapper: ETNSDataWrapper_parquet,
    date: int,
    tau: int,
    num_classes: int,
    synthetic_net_path: str,
):
    """
    Compute degree distributions for reference and synthetic data.

    Returns a dictionary with all degree data.
    """
    # Load reference data
    logger.info("Loading reference data...")
    X_reference, links_reference = wrapper.get_training_data_ETNs(
        date=date, return_links="all"
    )

    edge_index_reference = links_reference[:2, :]
    edge_attr_reference = links_reference[2:, :].t()

    # Compute reference degrees
    logger.info("Computing reference degrees...")
    in_degree_reference, out_degree_reference = typed_degrees_general(
        edge_index_reference,
        edge_attr_reference,
        num_nodes=X_reference.shape[0],
        num_edge_types=2**tau - 1,
        num_node_types=num_classes,
    )

    # Load synthetic network
    logger.info(f"Loading synthetic network from {synthetic_net_path}...")
    X_s, edge_index_s, edge_attr_s, new_index = load_net(synthetic_net_path)

    logger.info(
        f"Synthetic network: X_s shape={X_s.shape}, edges={edge_index_s.shape[1]}"
    )

    # Get proposed degrees from X features
    logger.info("Computing synthetic proposed degrees from X features...")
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
    ) = get_slices(X_s, tau, num_classes)

    in_degree_synthetic_proposed = (X_in_now.exp() - 1).floor().detach().cpu().numpy()
    out_degree_synthetic_proposed = (X_out_now.exp() - 1).floor().detach().cpu().numpy()

    # Compute realised degrees from edges
    logger.info("Computing synthetic realised degrees from edges...")
    in_degree_synthetic, out_degree_synthetic = typed_degrees_general(
        edge_index_s,
        edge_attr_s,
        num_nodes=X_s.shape[0],
        num_edge_types=2**tau - 1,
        num_node_types=num_classes,
    )

    # Prepare output dictionary
    degree_data = {
        "in_degree_reference": in_degree_reference.cpu().numpy(),
        "out_degree_reference": out_degree_reference.cpu().numpy(),
        "in_degree_synthetic": in_degree_synthetic.cpu().numpy(),
        "out_degree_synthetic": out_degree_synthetic.cpu().numpy(),
        "in_degree_synthetic_proposed": in_degree_synthetic_proposed,
        "out_degree_synthetic_proposed": out_degree_synthetic_proposed,
        "metadata": {
            "tau": tau,
            "num_classes": num_classes,
            "synthetic_net_path": synthetic_net_path,
        },
    }

    return degree_data


def compute_degree_distributions_main(cfg: DictConfig):
    """Compute and save degree distributions for the linking figure."""

    # Extract parameters
    tau = cfg.data.tau
    num_classes = cfg.data.num_classes
    dataset = cfg.data.name
    date = cfg.network.date if cfg.network.date is not None else cfg.data.date_range[1]

    # Get t and r from config (default to 0)
    t = cfg.get("degree_dist", {}).get("t", 0)
    r = cfg.get("degree_dist", {}).get("r", 0)

    # Set seeds
    seed = cfg.seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    logger.info(f"Computing degree distributions for {dataset}, tau={tau}, date={date}")

    # Load data wrapper
    wrapper = ETNSDataWrapper_parquet(*get_data_paths(cfg))

    # Find synthetic network
    project_name = get_project_name(cfg)
    synthetic_net_folder = cfg.paths.synthetic_networks

    try:
        synthetic_net_path = find_latest_synthetic_network(
            synthetic_net_folder, project_name, t=t, r=r
        )
    except FileNotFoundError as e:
        logger.error(f"Could not find synthetic network: {e}")
        logger.info(
            "Please run construct_network.py first to generate synthetic networks."
        )
        return

    # Compute degree distributions
    degree_data = compute_degree_distributions_data(
        cfg, wrapper, date, tau, num_classes, synthetic_net_path
    )

    # Save data
    output_dir = cfg.paths.degree_distributions
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/{project_name}_degree_distributions.pkl"

    with open(output_path, "wb") as f:
        pickle.dump(degree_data, f)

    logger.info(f"Saved degree distributions to {output_path}")
    logger.info(
        f"  in_degree_reference shape: {degree_data['in_degree_reference'].shape}"
    )
    logger.info(
        f"  out_degree_reference shape: {degree_data['out_degree_reference'].shape}"
    )
    logger.info(
        f"  in_degree_synthetic shape: {degree_data['in_degree_synthetic'].shape}"
    )
    logger.info(
        f"  out_degree_synthetic shape: {degree_data['out_degree_synthetic'].shape}"
    )
    logger.info(
        f"  in_degree_synthetic_proposed shape: {degree_data['in_degree_synthetic_proposed'].shape}"
    )
    logger.info(
        f"  out_degree_synthetic_proposed shape: {degree_data['out_degree_synthetic_proposed'].shape}"
    )


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
def main(cfg: DictConfig):
    compute_degree_distributions_main(cfg)


if __name__ == "__main__":
    main()
