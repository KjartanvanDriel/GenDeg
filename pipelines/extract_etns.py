"""
Hydra-based ETNS extraction pipeline.

Extracts Egocentric Temporal Networks (ETNs) from parquet edge data.

Usage:
    python pipelines/extract_etns.py                     # Default (tgbl_flight)
    python pipelines/extract_etns.py data=tgbl_flight    # TGBL-Flight dataset
    python pipelines/extract_etns.py data.tau=3          # Override tau
    python pipelines/extract_etns.py -m data.tau=2,3,4   # Sweep over tau
"""

import logging

import hydra
from omegaconf import DictConfig

logger = logging.getLogger(__name__)

from generalized_degrees.config.hydra_resolvers import register_resolvers
from generalized_degrees.data.etns_extraction.extract_etns_parquet import extract_ETNS

# Register custom resolvers before Hydra initializes
register_resolvers()


def get_etns_paths(cfg: DictConfig) -> tuple[str, str | None, str]:
    """
    Get weights, nodes parquet paths and output directory from config.

    Returns:
        Tuple of (weights_parquet, nodes_parquet, output_dir)
    """
    base = f"{cfg.paths.data_root}/{cfg.paths.datasets[cfg.data.name]}"

    # Handle TIGGER flights with dynamic date_index paths
    if cfg.data.name == "tigger_flights":
        date_index = cfg.data.get("date_index", 0)
        weights_path = f"{base}/tgbl-flight-etns_out_{date_index}/{cfg.data.weights_file}"
        output_dir = f"{base}/tgbl-flight-etns_out_{date_index}"
    else:
        weights_path = f"{base}/{cfg.data.weights_file}"
        # Handle output suffix for variants (original/sampled)
        output_suffix = cfg.data.get("etns_output_suffix", None)
        if output_suffix:
            output_dir = f"{base}/{cfg.paths.etns_output}_{output_suffix}"
        else:
            output_dir = f"{base}/{cfg.paths.etns_output}"

    # Handle null nodes_file
    nodes_path = None
    if cfg.data.nodes_file is not None:
        nodes_path = f"{base}/{cfg.data.nodes_file}"

    return (weights_path, nodes_path, output_dir)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def extract(cfg: DictConfig):
    """Run ETNS extraction with Hydra configuration."""

    weights_parquet, nodes_parquet, output_dir = get_etns_paths(cfg)

    # Map config to extract_ETNS parameters
    columns_weights = (
        cfg.data.link_columns.target,
        cfg.data.link_columns.source,
        cfg.data.link_columns.timestamp,
    )

    # Handle null node_columns for datasets without node files
    columns_nodes = None
    if cfg.data.node_columns is not None:
        columns_nodes = (
            cfg.data.node_columns.id,
            cfg.data.node_columns.attribute,
        )

    chunk_size = cfg.data.etns_chunk_size or 1000
    direction = cfg.data.etns_direction or "in"

    logger.info(
        f"Extracting ETNs for {cfg.data.name} with tau={cfg.data.tau}, "
        f"classes={list(cfg.data.classes)}, date_range={list(cfg.data.date_range)}, "
        f"chunk_size={chunk_size}, direction={direction}"
    )

    extract_ETNS(
        weights_parquet=weights_parquet,
        nodes_parquet=nodes_parquet,
        output_dir=output_dir,
        tau=cfg.data.tau,
        attributes=tuple(cfg.data.classes),
        date_range=cfg.data.etns_date_range,
        chunk_size=chunk_size,
        direction=direction,
        columns_weights=columns_weights,
        columns_nodes=columns_nodes,
        delta_date=cfg.data.delta_date,
    )


if __name__ == "__main__":
    extract()
