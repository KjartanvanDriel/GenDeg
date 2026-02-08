"""
Evaluate Jaccard similarity between synthetic and reference temporal networks.

See ejc_spec.md for detailed specification.
"""

import os
import pickle

import hydra
import torch
from omegaconf import DictConfig

from generalized_degrees.config.hydra_resolvers import get_device, register_resolvers
from generalized_degrees.config.paths import get_data_paths, get_project_name
from generalized_degrees.io.etns_data_wrapper import ETNSDataWrapper_parquet
from generalized_degrees.io.io import load_net
from generalized_degrees.network_generation.transition_network import typed_degrees

register_resolvers()


# =============================================================================
# Edge Attribute Helpers
# =============================================================================


def is_active_at(edge_attr: torch.Tensor, offset: int) -> torch.Tensor:
    """
    Check if edge is active at time t - offset.

    Edge attributes are τ-bit integers where bit i indicates activity at t-i.
    Bit 0 (LSB) = active now, bit 1 = active at t-1, etc.

    Parameters
    ----------
    edge_attr : torch.Tensor
        Edge attributes as integers encoding temporal activity.
    offset : int
        Time offset (0 = current time, 1 = t-1, etc.)

    Returns
    -------
    torch.Tensor
        Boolean mask of edges active at the specified time.
    """
    return (edge_attr >> offset) & 1 == 1


# =============================================================================
# Jaccard Similarity Functions
# =============================================================================


def jaccard_firm_ids(
    firm_ids_a: torch.Tensor,
    firm_ids_b: torch.Tensor,
    symmetric: bool = True,
    norm_firm_ids: torch.Tensor = None,
    device: torch.device = None,
) -> float:
    """
    Compute Jaccard similarity between two sets of firm IDs.

    Parameters
    ----------
    firm_ids_a, firm_ids_b : torch.Tensor
        Sets of firm IDs to compare.
    symmetric : bool, default True
        If True, use |A ∩ B| / |A ∪ B|. If False, use |A ∩ B| / |A|.
    norm_firm_ids : torch.Tensor, optional
        If provided, use this set's size as denominator.
    device : torch.device, optional
        Device to create new tensors on. If None, uses device of firm_ids_a.

    Returns
    -------
    float
        Jaccard index in [0, 1].
    """
    if device is None:
        device = firm_ids_a.device
    
    inter = torch.isin(firm_ids_a, firm_ids_b).sum()

    if norm_firm_ids is not None:
        union = torch.tensor(norm_firm_ids.numel(), device=device)
    else:
        union = (
            firm_ids_a.numel() + firm_ids_b.numel() - inter
            if symmetric
            else torch.tensor(firm_ids_a.numel(), device=device)
        )

    return (inter.float() / union.float()).item() if union > 0 else 0.0


def jaccard_edge_index(
    edge_index_a: torch.Tensor,
    edge_index_b: torch.Tensor,
    *,
    undirected: bool = False,
    symmetric: bool = True,
    norm_edge_index: torch.Tensor = None,
    device: torch.device = None,
) -> float:
    """
    Compute Jaccard similarity between two edge sets.

    Parameters
    ----------
    edge_index_a, edge_index_b : torch.Tensor, shape [2, E]
        Edge lists in PyG format.
    undirected : bool, default False
        If True, (u,v) and (v,u) are treated as the same edge.
    symmetric : bool, default True
        If True, use |A ∩ B| / |A ∪ B|. If False, use |A ∩ B| / |A|.
    norm_edge_index : torch.Tensor, optional
        If provided, use this edge set's size as denominator.
    device : torch.device, optional
        Device to create new tensors on. If None, uses device of edge_index_a.

    Returns
    -------
    float
        Jaccard index in [0, 1].
    """
    if device is None:
        device = edge_index_a.device
    
    for name, ei in {"A": edge_index_a, "B": edge_index_b}.items():
        if ei.ndim != 2 or ei.size(0) != 2:
            raise ValueError(f"edge_index_{name} must have shape [2, E].")

    # Canonical ordering for undirected graphs
    if undirected:
        ei_a = edge_index_a.clone()
        ei_b = edge_index_b.clone()

        mask = ei_a[0] > ei_a[1]
        ei_a[:, mask] = ei_a.flip(0)[:, mask]

        mask = ei_b[0] > ei_b[1]
        ei_b[:, mask] = ei_b.flip(0)[:, mask]
    else:
        ei_a, ei_b = edge_index_a, edge_index_b

    # Linearize edges: src * N + dst
    max_nodes = 1 + max(ei_a.max().item(), ei_b.max().item())
    lin_a = ei_a[0] * max_nodes + ei_a[1]
    lin_b = ei_b[0] * max_nodes + ei_b[1]

    # Deduplicate
    lin_a = torch.unique(lin_a)
    lin_b = torch.unique(lin_b)

    # Compute intersection
    inter = torch.isin(lin_a, lin_b).sum()

    if norm_edge_index is not None:
        union = torch.tensor(norm_edge_index.numel() / 2, device=device)
    else:
        union = (
            lin_a.numel() + lin_b.numel() - inter
            if symmetric
            else torch.tensor(lin_a.numel(), device=device)
        )

    return (inter.float() / union.float()).item() if union > 0 else 0.0


# =============================================================================
# Data Loading Functions
# =============================================================================


def discover_latest_modelId(synthetic_net_folder: str, project_name: str) -> str:
    """Find the most recent modelId from synthetic network files."""
    files = os.listdir(synthetic_net_folder)
    files = [f for f in files if f.startswith(project_name)]
    latest_file = max(
        files,
        key=lambda f: os.path.getmtime(os.path.join(synthetic_net_folder, f)),
    )
    return latest_file.split("modelId=")[1].split("_")[0]


def discover_synthetic_files(
    synthetic_net_folder: str, modelId: str
) -> tuple[list[int], list[int]]:
    """
    Discover available t_values and r_values from synthetic network files.

    Returns
    -------
    t_values : list[int]
        Sorted list of time steps.
    r_values : list[int]
        Sorted list of repetition indices.
    """
    pattern = f"modelId={modelId}"
    matching_files = [f for f in os.listdir(synthetic_net_folder) if pattern in f]

    r_values = sorted(set(int(f.split("r=")[1].split("_")[0]) for f in matching_files))
    t_values = sorted(set(int(f.split("t=")[1].split(".")[0]) for f in matching_files))

    return t_values, r_values


# =============================================================================
# Firm Tracking Functions
# =============================================================================


def compute_possible_firm_ids(
    firm_ids: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    tau: int,
) -> torch.Tensor:
    """
    Compute which firms have identifiable patterns (non-zero out-degree for historical edges).

    Only firms that can be identified at t=0 should be included in comparisons.
    """
    has_history = edge_attr >> 1 > 0

    out_degree, _ = typed_degrees(
        edge_index[:, has_history],
        edge_attr[has_history],
        num_nodes=firm_ids.shape[0],
        num_types=2**tau - 1,
    )

    return firm_ids[out_degree.sum(dim=1) > 0]


# =============================================================================
# Main Evaluation Function
# =============================================================================


def evaluate_jaccard(
    cfg: DictConfig,
    wrapper: ETNSDataWrapper_parquet,
    project_name: str,
    modelId: str,
    r: int,
    t_values: list[int],
    device: torch.device,
):
    """
    Evaluate Jaccard similarity between reference and synthetic networks over time.

    Computes metrics comparing ref[0] vs ref[t], ref[0] vs syn[t], and syn[t] vs ref[t]
    for both firm IDs and edges.
    
    Parameters
    ----------
    device : torch.device
        Device to use for tensor operations.
    """
    synthetic_net_folder = f"{cfg.paths.synthetic_networks}"

    # Tracking dictionaries
    network_size_reference_nodes = {}
    network_size_reference_edges = {}
    network_size_synthetic_nodes = {}
    network_size_synthetic_edges = {}

    reference_firms = {}
    reference_edges = {}
    synthetic_firm_ids = {}
    synthetic_edges = {}

    previous_synthetic_firm_ids = {}
    filter_size = {}

    # Build firm mapping across all time steps
    all_firm_ids = wrapper.get_firm_ids(
        [
            cfg.data.date_range[1],
            cfg.data.date_range[1] + len(t_values),
        ]
    )
    firm_mapping = {str(e): i for i, e in enumerate(all_firm_ids)}

    possible_firm_ids = None

    # Process each time step
    for i in range(len(t_values) + 1):
        current_date = cfg.data.date_range[1] + i

        # Load reference network
        _, links_reference = wrapper.get_training_data_ETNs(
            date=current_date, return_links=True
        )
        firm_ids = torch.tensor(
            [[firm_mapping[str(e)]] for e in wrapper.get_firm_ids(current_date)],
            device=device,
        )

        edge_index_reference = links_reference[:2, :].to(torch.int).to(device)
        edge_attr_reference = links_reference[2, :].t().to(torch.int).to(device)

        # At t=0, compute possible firms (those with identifiable patterns)
        if i == 0:
            possible_firm_ids = compute_possible_firm_ids(
                firm_ids, edge_index_reference, edge_attr_reference, cfg.data.tau
            )
            previous_synthetic_firm_ids[i] = firm_ids
            filter_size[i] = firm_ids.shape[0]

        # Extract edges active at t-1 (bit position 1)
        active_last_date = is_active_at(edge_attr_reference, 1)
        reference_edges[i] = torch.stack(
            [
                firm_ids[edge_index_reference[0][active_last_date]],
                firm_ids[edge_index_reference[1][active_last_date]],
            ]
        )[..., 0]

        # Compute alive firms for reference
        out_degree, in_degree = typed_degrees(
            edge_index_reference[:, active_last_date],
            edge_attr_reference[active_last_date],
            num_nodes=firm_ids.shape[0],
            num_types=2**cfg.data.tau - 1,
        )
        firms_alive = (in_degree.sum(dim=1) > 0) | (out_degree.sum(dim=1) > 0)

        network_size_reference_nodes[i] = firms_alive.sum().item()
        network_size_reference_edges[i] = (
            is_active_at(edge_attr_reference, 0).sum().item()
        )

        reference_firms[i] = firm_ids[firms_alive]

        # Filter reference edges to firms present at t=0
        reference_edges[i] = reference_edges[i][
            :,
            torch.isin(reference_edges[i][0], reference_firms[0])
            & torch.isin(reference_edges[i][1], reference_firms[0]),
        ]

        # Load and process synthetic network for t > 0
        if i > 0:
            synthetic_net, synthetic_edge_index, synthetic_edge_attr, keep_mask = (
                load_net(
                    f"{synthetic_net_folder}/{project_name}_modelId={modelId}_r={r}_t={t_values[i - 1]}.pt"
                )
            )
            # Move synthetic network tensors to device
            synthetic_net = synthetic_net.to(device)
            synthetic_edge_index = synthetic_edge_index.to(device)
            synthetic_edge_attr = synthetic_edge_attr.to(device)
            keep_mask = keep_mask.to(device)

            # Update synthetic firm ID tracking
            previous_synthetic_firm_ids[i] = previous_synthetic_firm_ids[i - 1][
                : filter_size[i - 1]
            ][keep_mask[: filter_size[i - 1]]]
            filter_size[i] = keep_mask[: filter_size[i - 1]].sum()

            # Compute alive firms in synthetic network
            out_degree, in_degree = typed_degrees(
                synthetic_edge_index,
                synthetic_edge_attr[:, 0],
                num_nodes=synthetic_net.shape[0],
                num_types=2**cfg.data.tau - 1,
            )
            # Check for activity at current time (even indices in typed degrees)
            supplier_alive = out_degree[:, ::2].sum(dim=1) > 0
            customer_alive = in_degree[:, ::2].sum(dim=1) > 0
            keep_alive_firms = supplier_alive | customer_alive

            network_size_synthetic_nodes[i] = keep_alive_firms.sum().item()
            network_size_synthetic_edges[i] = (
                is_active_at(synthetic_edge_attr[:, 0], 0).sum().item()
            )

            synthetic_firm_ids[i] = previous_synthetic_firm_ids[i][
                keep_alive_firms[: len(previous_synthetic_firm_ids[i])]
            ]

            # Extract synthetic edges active at current time
            edge_mask = (
                is_active_at(synthetic_edge_attr[:, 0], 0)
                & (synthetic_edge_index[0] < len(previous_synthetic_firm_ids[i]))
                & (synthetic_edge_index[1] < len(previous_synthetic_firm_ids[i]))
            )

            synthetic_edges[i] = torch.stack(
                (
                    previous_synthetic_firm_ids[i][synthetic_edge_index[0][edge_mask]],
                    previous_synthetic_firm_ids[i][synthetic_edge_index[1][edge_mask]],
                )
            )[..., 0]

    # Filter everything to possible firms
    for i in range(len(t_values) + 1):
        reference_firms[i] = reference_firms[i][
            torch.isin(reference_firms[i], possible_firm_ids)
        ]
        reference_edges[i] = reference_edges[i][
            :,
            torch.isin(reference_edges[i][0], possible_firm_ids)
            & torch.isin(reference_edges[i][1], possible_firm_ids),
        ]
        if i > 0:
            synthetic_firm_ids[i] = synthetic_firm_ids[i][
                torch.isin(synthetic_firm_ids[i], possible_firm_ids)
            ]
            synthetic_edges[i] = synthetic_edges[i][
                :,
                torch.isin(synthetic_edges[i][0], possible_firm_ids)
                & torch.isin(synthetic_edges[i][1], possible_firm_ids),
            ]

    # Compute Jaccard similarities
    jaccard_firm_ref = []
    jaccard_firm_syn = []
    jaccard_firm_syn_syn = []
    jaccard_edge_ref = []
    jaccard_edge_syn = []
    jaccard_edge_syn_syn = []

    for t in range(len(reference_firms)):
        # ref[0] vs ref[t]
        jaccard_firm_ref.append(
            jaccard_firm_ids(reference_firms[0], reference_firms[t], symmetric=False, device=device)
        )
        jaccard_edge_ref.append(
            jaccard_edge_index(reference_edges[0], reference_edges[t], symmetric=False, device=device)
        )

        if t > 0:
            # ref[0] vs syn[t]
            jaccard_firm_syn.append(
                jaccard_firm_ids(
                    reference_firms[0], synthetic_firm_ids[t], symmetric=False, device=device
                )
            )
            jaccard_edge_syn.append(
                jaccard_edge_index(
                    reference_edges[0], synthetic_edges[t], symmetric=False, device=device
                )
            )

            # syn[t] vs ref[t] (normalized)
            j_firm_num = jaccard_firm_ids(
                synthetic_firm_ids[t],
                reference_firms[t],
                symmetric=False,
                norm_firm_ids=reference_firms[0],
                device=device,
            )
            j_firm_denom = jaccard_firm_ids(
                reference_firms[t],
                reference_firms[0],
                symmetric=False,
                norm_firm_ids=reference_firms[0],
                device=device,
            )
            jaccard_firm_syn_syn.append(
                j_firm_num / j_firm_denom if j_firm_denom > 0 else 0.0
            )

            jaccard_edge_syn_syn.append(
                jaccard_edge_index(
                    synthetic_edges[t],
                    reference_edges[t],
                    symmetric=False,
                    norm_edge_index=reference_edges[t],
                    device=device,
                )
            )

    # Stack results into tensors (move to CPU for saving)
    jaccard_tensor = torch.stack(
        [
            torch.tensor(jaccard_firm_ref, device=device),
            torch.tensor([0.0] + jaccard_firm_syn, device=device),
            torch.tensor([0.0] + jaccard_firm_syn_syn, device=device),
            torch.tensor(jaccard_edge_ref, device=device),
            torch.tensor([0.0] + jaccard_edge_syn, device=device),
            torch.tensor([0.0] + jaccard_edge_syn_syn, device=device),
        ],
        dim=1,
    ).cpu()

    size_tensor = torch.stack(
        [
            torch.tensor(list(network_size_reference_nodes.values()), device=device),
            torch.tensor(list(network_size_reference_edges.values()), device=device),
            torch.tensor([0.0] + list(network_size_synthetic_nodes.values()), device=device),
            torch.tensor([0.0] + list(network_size_synthetic_edges.values()), device=device),
        ],
        dim=1,
    ).cpu()

    # Save outputs
    os.makedirs(f"{cfg.paths.jaccard_index}", exist_ok=True)
    os.makedirs(f"{cfg.paths.network_size}", exist_ok=True)

    filename = f"{project_name}_modelId={modelId}_r={r}.pkl"

    with open(f"{cfg.paths.jaccard_index}/{filename}", "wb") as f:
        pickle.dump(jaccard_tensor, f)

    with open(f"{cfg.paths.network_size}/{filename}", "wb") as f:
        pickle.dump(size_tensor, f)


# =============================================================================
# Entry Point
# =============================================================================


def evaluate_jaccard_clean(cfg: DictConfig):
    device = get_device(cfg.device)
    wrapper = ETNSDataWrapper_parquet(*get_data_paths(cfg))

    project_name = get_project_name(cfg)
    synthetic_net_folder = f"{cfg.paths.synthetic_networks}"

    # Auto-detect modelId if not specified
    modelId = cfg.network.modelId or discover_latest_modelId(
        synthetic_net_folder, project_name
    )

    # Discover t_values and r_values from files
    t_values, r_values = discover_synthetic_files(synthetic_net_folder, modelId)

    for r in r_values:
        evaluate_jaccard(cfg, wrapper, project_name, modelId, r, t_values, device)


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
def main(cfg: DictConfig):
    evaluate_jaccard_clean(cfg)


if __name__ == "__main__":
    main()
