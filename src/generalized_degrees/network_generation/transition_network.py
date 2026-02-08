# We need to build a function that will take an alpha_beta, edge_index and edge_attr
# and return the next state of the network

# to clarify, the 0th component of the edge_attr is the type of edge,
# for example if k=2, then the edge can just only be 1 representing the active edge
# for k=3, the edge can be 1,2,3 representing the edges 01, 10, and 11

# given that we clean the network at each step, we also need to return the mapping of the node in one timestep to the next

# Sequentially we
# 1. Add nodes to the network (optional with argument)
# 2. Sample alpha_beta using the model and transition the network
# 3. Remove the nodes that have n of \vec{0}
# 4. Calculate the scores for the existing edges as well as the new edges
#    and select the edges to be added

# def sample_neighbors(edge_index, scores, k_vec, num_nodes=None):

import time

import torch
from torch.distributions.gumbel import Gumbel
from torch_geometric.utils import subgraph
from tqdm import tqdm

from generalized_degrees.network_generation.sample_neighbors import sample_neighbors

# The shape of net is [N, 2 * (2**k - 1)]


def get_slices(X, tau, num_node_types, return_date=False, return_date_slice=True):
    X_date = X[:, :1] if return_date else None
    X_node_types = X[:, int(return_date) : int(return_date) + num_node_types]
    X_in_prev = X[
        :,
        int(return_date) + num_node_types : int(return_date)
        + num_node_types * (2 ** (tau - 1)),
    ]
    X_in_now = X[
        :,
        int(return_date) + num_node_types * (2 ** (tau - 1)) : int(return_date)
        + num_node_types * (2**tau),
    ]
    X_in_now_beta = X_in_now[:, :num_node_types]
    X_in_now_alpha = X_in_now[:, num_node_types:]

    X_out_prev = X[
        :,
        int(return_date) + num_node_types * (2**tau) : int(return_date)
        + num_node_types * (3 * 2 ** (tau - 1) - 1),
    ]
    X_out_now = X[:, int(return_date) + num_node_types * (3 * 2 ** (tau - 1) - 1) :]
    X_out_now_beta = X_out_now[:, :num_node_types]
    X_out_now_alpha = X_out_now[:, num_node_types:]

    return (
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
        )
        if return_date_slice
        else (
            X_node_types,
            X_in_prev,
            X_in_now,
            X_in_now_beta,
            X_in_now_alpha,
            X_out_prev,
            X_out_now,
            X_out_now_beta,
            X_out_now_alpha,
        )
    )


def get_tau(F, num_node_types):
    # F is the number of features
    # F = num_node_types * (1+ 2 * (2**tau - 1) )
    return int(torch.log2(torch.tensor(F) / num_node_types + 1)) - 1


def topk_mask(arg_scores: torch.Tensor, beta: torch.Tensor) -> torch.BoolTensor:
    R, C = arg_scores.shape
    device = arg_scores.device

    # Create rank matrix: ranks[row, col] = position of row in sorted order
    ranks = torch.empty_like(arg_scores, dtype=torch.long, device=device)
    col_idx = torch.arange(C, device=device).expand(R, C)
    row_pos = torch.arange(R, device=device).unsqueeze(1).expand(R, C)

    return torch.stack(
        [
            arg_scores[row_pos < beta.unsqueeze(0)],
            col_idx[row_pos < beta.unsqueeze(0)],
        ],
    ).t()

    ranks[arg_scores, col_idx] = row_pos

    # Compare rank against beta to create mask
    return ranks < beta.unsqueeze(0)


def typed_degrees_general(
    edge_index,
    edge_attr,
    num_nodes=None,
    num_edge_types=None,
    num_node_types=None,
    shift=1,
):
    if num_nodes is None:
        num_nodes = int(edge_index.max()) + 1

    if num_edge_types is None:
        num_edge_types = edge_attr[:, 0].max().to(torch.int64)

    if num_node_types is None:
        num_node_types = edge_attr[:, 1].max().to(torch.int64)

    edge_type_in = (edge_attr[:, 0] - shift) * num_node_types + edge_attr[
        :, 1
    ]  # We sum the id's of the incoming node
    edge_type_out = (edge_attr[:, 0] - shift) * num_node_types + edge_attr[
        :, 2
    ]  # We sum the id's of the incoming node

    assert edge_type_in.shape[0] == edge_index.shape[1]
    assert edge_type_out.shape[0] == edge_index.shape[1]
    assert edge_type_in.dim() == 1
    assert edge_type_out.dim() == 1

    src, dst = edge_index.to(torch.int64)  # shape [E]

    ones = torch.ones_like(edge_type_in, dtype=torch.int64)

    # ---- flatten (node, type) into a single index ----
    out_index = (src * num_edge_types * num_node_types + edge_type_out).to(
        torch.int64
    )  # (N · T)-sized domain
    in_index = (dst * num_edge_types * num_node_types + edge_type_in).to(torch.int64)

    out_flat = torch.zeros(
        num_nodes * num_edge_types * num_node_types,
        dtype=ones.dtype,
        device=ones.device,
    ).scatter_add_(0, out_index, ones)
    in_flat = torch.zeros(
        num_nodes * num_edge_types * num_node_types,
        dtype=ones.dtype,
        device=ones.device,
    ).scatter_add_(0, in_index, ones)

    out_deg = out_flat.view(num_nodes, num_edge_types * num_node_types)

    in_deg = in_flat.view(num_nodes, num_edge_types * num_node_types)
    return in_deg, out_deg


# Original typed_degrees call:
# out_deg, in_deg = typed_degrees(edge_index, edge_type, num_nodes, num_types)


# Equivalent typed_degrees_general call:
def typed_degrees(edge_index, edge_type, num_nodes=None, num_types=None):
    """
    Call typed_degrees_general to behave like typed_degrees
    """
    if num_nodes is None:
        num_nodes = int(edge_index.max()) + 1

    if num_types is None:
        num_types = edge_type.max().to(torch.int64)

    # Transform edge_type to edge_attr format
    # edge_attr[:, 0] = edge_type (edge type)
    # edge_attr[:, 1] = 0 (source node type - all same type)
    # edge_attr[:, 2] = 0 (destination node type - all same type)
    edge_attr = torch.stack(
        [
            edge_type,  # edge type
            torch.zeros_like(edge_type),  # source node type (all 0)
            torch.zeros_like(edge_type),  # destination node type (all 0)
        ],
        dim=1,
    )

    # Call typed_degrees_general with num_node_types=1 (homogeneous network)
    in_deg, out_deg = typed_degrees_general(
        edge_index=edge_index,
        edge_attr=edge_attr,
        num_nodes=num_nodes,
        num_edge_types=num_types,
        num_node_types=1,  # Only one node type (homogeneous)
        shift=1,
    )

    # Reshape output to match typed_degrees format [N, T]
    # Since num_node_types=1, the output is [N, num_edge_types*1] = [N, num_types]
    return out_deg, in_deg


def death_criteria_n_general(net, tau, num_node_types, return_date=False):
    """input is a [N, num_node_types + num_node_types * 2 * (2**tau - 1)] tensor,
    the first num_node_types are the one-hot encoded node types
    the next num_node_types * (2**tau - 1) are related to the in-degrees
    the last num_node_types * (2**tau - 1) are related to the out-degrees
    """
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
    ) = get_slices(net, tau, num_node_types, return_date)

    return (X_in_prev.sum(dim=1) + X_out_prev.sum(dim=1)) == 0


"""
def death_criteria_alpha_beta(net):

    k = int(torch.tensor(net.shape[1] + 2).log2() - 1)
    return (
        net[:, 2 ** (k - 1) - 1 : 2**k - 1].sum(dim=1)
        + net[:, 2**k - 1 + 2 ** (k - 1) - 1 :].sum(dim=1)
    ) == 0
"""


def clean_network(edge_index, edge_attr, remove, *node_tensors):
    """
    Args
    ----
    edge_index : LongTensor [2, E]
    edge_attr  : Tensor     [E, …]
    remove     : BoolTensor [N]  -- True → drop node
    *node_tensors : any number of tensors whose first dim is N

    Returns
    -------
    cleaned_nodes : list of tensors
    new_edge_index, new_edge_attr
    old_to_new : LongTensor [N]   (-1 where node was dropped)
    """

    keep = ~remove  # nodes we keep
    old_to_new = torch.full_like(remove, -1, dtype=torch.long)
    old_to_new[keep] = torch.arange(keep.sum(), device=remove.device)

    # mask edges where *both* endpoints survive
    e_src, e_dst = edge_index
    edge_keep = keep[e_src] & keep[e_dst]

    new_edge_index = old_to_new[edge_index[:, edge_keep]]
    new_edge_attr = edge_attr[edge_keep]

    cleaned_nodes = [t[keep] for t in node_tensors]

    if len(cleaned_nodes) == 1:
        return cleaned_nodes[0], new_edge_index, new_edge_attr, old_to_new
    else:
        return cleaned_nodes, new_edge_index, new_edge_attr, old_to_new


def transition_network_basic(
    X,
    edge_index,
    edge_attr,
    model,
    model_node_types,  # sampling the node types for the new nodes
    num_node_types,
    num_new_nodes=0,
    scale=1.0,
    debug=False,
    date=None,
):
    """

    the structure of the net_log is
    - first num_node_types are the node types (one-hot encoded)
    - next num_node_types * (2**(tau-1) - 1) are the in-degrees of the last tau-1 timesteps
    - next num_node_types * 2**(tau-1) are the remaining in-degrees
    - next num_node_types * (2**(tau-1) - 1) are the out-degrees of the last tau-1 timesteps
    - next num_node_types * 2**(tau-1) are the remaining out-degrees

    | node_types | X_in_prev       | X_in_now                    | X_out_prev              | X_out_now                          |
    Start at:
    | 0          | num_node_types  | num_node_types * 2**(tau-1) | num_node_types * 2**tau | num_node_types * (3*2**(tau-1) -1) |

    """

    """TODO:
    - Add node types
    - make sure the index is not off by one !!!!!

    """
    assert edge_attr.dtype == torch.int
    assert edge_index.dtype == torch.int
    assert X.dtype == torch.float32

    tau = get_tau(X.shape[1], num_node_types)
    device = X.device
    # 1. Add nodes to the network (optional)
    X = torch.cat(
        [
            X,
            torch.zeros((num_new_nodes, X.shape[1]), device=device, dtype=X.dtype),
        ],
        dim=0,
    ).clone()  # We get the old X out of memory
    N = X.shape[0]
    # Sample the node types for the new nodes
    if num_new_nodes > 0:
        X[-num_new_nodes:, :num_node_types] = model_node_types.sample(num_new_nodes).to(
            device
        )

    """ Permute the nodes"""
    # Random permutation of the nodes
    shuffled_node_ids = torch.randperm(X.shape[0], device=device)
    # shuffled_node_ids = torch.arange(X.shape[0])
    shuffled_node_ids_inverse = torch.argsort(shuffled_node_ids)

    X = X[shuffled_node_ids]
    edge_index[0] = shuffled_node_ids_inverse[edge_index[0]]
    edge_index[1] = shuffled_node_ids_inverse[edge_index[1]]
    edge_attr = edge_attr

    """ Define various slices X_* of the node features X """
    (
        X_node_types,  # [N, num_node_types]
        X_in_prev,  # [N, num_node_types * (2**(tau-1) - 1)]
        X_in_now,  # [N, num_node_types * 2**(tau-1)]
        X_in_now_beta,  # [N, num_node_types]
        X_in_now_alpha,  # [N, num_node_types]
        X_out_prev,  # [N, num_node_types * (2**(tau-1) - 1)]
        X_out_now,  # [N, num_node_types * 2**(tau-1)]
        X_out_now_beta,  # [N, num_node_types]
        X_out_now_alpha,  # [N, num_node_types]
    ) = get_slices(X, tau, num_node_types, return_date_slice=False)

    """ Partition the network into the different node types """
    node_type_mask = X_node_types.bool().t()
    node_type__type_indices = torch.nonzero(node_type_mask.t(), as_tuple=True)[
        1
    ]  # indices also correspond to the node type!
    node_type__node_indices = node_type_mask.cumsum(dim=1) - 1

    X[:, num_node_types:] = torch.log((X[:, num_node_types:].exp() - 1) / scale + 1)

    context = torch.cat(
        [
            (
                torch.ones(X_node_types.size(0), 1, device=device, dtype=X.dtype) * date
                if date is not None
                else torch.zeros(
                    (X_node_types.size(0), 0), device=device, dtype=X.dtype
                )
            ),
            X_node_types,
            X_in_prev / 8,
            X_out_prev / 8,
        ],
        dim=1,
    )
    # Sample the alpha_beta
    alpha_beta = model.sample(N, context)

    # Define slices of the alpha_beta
    beta_in = alpha_beta[:, :num_node_types]
    alpha_in = alpha_beta[:, num_node_types : num_node_types * 2 ** (tau - 1)]

    beta_out = alpha_beta[
        :, num_node_types * 2 ** (tau - 1) : num_node_types * (2 ** (tau - 1) + 1)
    ]
    alpha_out = alpha_beta[:, num_node_types * (2 ** (tau - 1) + 1) :]

    # Update the X
    X_in_now_beta[:] = torch.log((beta_in.exp() - 1).floor() + 1)
    X_in_now_alpha[:] = torch.log((torch.exp(X_in_prev) * alpha_in).floor() + 1)
    X_out_now_beta[:] = torch.log((beta_out.exp() - 1).floor() + 1)
    X_out_now_alpha[:] = torch.log((torch.exp(X_out_prev) * alpha_out).floor() + 1)

    new_nodes_sum = (X[shuffled_node_ids_inverse[-num_new_nodes:]].exp() - 1).sum(dim=0)
    all_nodes_sum = (X[:].exp() - 1).sum(dim=0)

    if debug:
        print("-" * 30)
        print(f"New nodes: {new_nodes_sum}")
        print(f"All nodes: {all_nodes_sum}")
        print("-" * 30)

    """
    # TODO, check if this pruning is correct
    keep_alpha_beta = ~death_criteria_alpha_beta(next_net_log)
    print(
        (~keep_alpha_beta).sum(),
        "expected total to die",
        (~keep_alpha_beta[: net_log.shape[0]]).sum(),
        "expected old to die",
    )

    edge_index, edge_attr = subgraph(
        keep_alpha_beta, edge_index, edge_attr, relabel_nodes=True
    )
    next_net_log = next_net_log[keep_alpha_beta]
    i_alpha_beta = i_alpha_beta[keep_alpha_beta]
    o_alpha_beta = o_alpha_beta[keep_alpha_beta]
    """

    # 4. Calculate the scores for the existing edges as well as the new edges
    ## new edges
    node_ids = torch.arange(X.shape[0], device=device)
    batch_size = 1000
    new_edge_index = []
    new_edge_attr = []
    t = time.time()

    # Next_net_log copy,
    # Rescale to match the in-stubs
    # subtract after each batch """ WE DO THIS LATER "
    """
    attachment_counts = next_net_log.clone().exp() - 1
    # Rescale to match the in-stubs
    attachment_counts[:, 2**k - 1 + 2 ** (k - 1) - 1] = (
        attachment_counts[:, 2**k - 1 + 2 ** (k - 1) - 1]
        * attachment_counts.sum(dim=0)[2 ** (k - 1) - 1]
        / attachment_counts.sum(dim=0)[2**k - 1 + 2 ** (k - 1) - 1]
        * scale
        * 1.1
    ).floor()
    """
    attachment_counts = (X_out_now.exp() - 1).round()

    bar = tqdm(
        enumerate(
            zip(
                node_ids.split(batch_size),
                node_type__type_indices.split(batch_size),
                X_in_now_beta.split(batch_size),
                X_in_now_alpha.split(batch_size),
            )
        ),
        total=N // batch_size + 1,
    )

    for i, (
        node_ids__batch,
        node_type__type_indices__batch,
        X_in_now_beta__batch,
        X_in_now_alpha__batch,
    ) in bar:
        # bar.set_description(f"Batch ({i}/{len(node_ids.split(batch_size))})")

        ### --- New edges --- ###

        """
        total_out = (
            (next_net_log[:, 2**k - 1 : 2**k - 1 + 2 ** (k - 1) - 1].exp() - 1).floor()
        ).sum(
            dim=1
        )  # TODO
        """

        # N = next_net_log.shape[0] - num_new_nodes

        # We are now attaching to different node types, so that each has a probability
        # Of being attached to for

        for node_type in range(num_node_types):
            # Connecting to nodes of type node_type

            log_p_beta = attachment_counts[node_type_mask[node_type], :][
                :, node_type__type_indices__batch
            ].log()

            log_p_beta = log_p_beta + Gumbel(loc=torch.tensor(0.0, device=device), scale=torch.tensor(1.0, device=device)).sample(log_p_beta.shape)

            # remove edges that already exist
            in_batch_mask = torch.isin(edge_index[1], node_ids__batch)
            in_group_mask = node_type_mask[node_type, edge_index[0]]
            edge_index__in_batch = edge_index[:, in_batch_mask & in_group_mask]
            edge_attr__in_batch = edge_attr[in_batch_mask & in_group_mask]

            # remove edges that already exist
            log_p_beta[
                node_type__node_indices[
                    node_type, edge_index__in_batch[0]
                ],  # This needs to be changed with the use of the cumsum indexing
                edge_index__in_batch[1] - node_ids__batch.min(),
            ] = float("-inf")

            """ remove self loop """
            # Get nodes of the current type in the loop
            batch_nodes_in_group_mask = node_type_mask[node_type, node_ids__batch]

            log_p_beta[
                node_type__node_indices[
                    node_type__type_indices__batch[batch_nodes_in_group_mask],
                    node_ids__batch[batch_nodes_in_group_mask],
                ],
                torch.arange(len(node_ids__batch), device=device)[batch_nodes_in_group_mask],
            ] = float("-inf")

            """ ABOVE NOT CHECKED"""

            """ Sample the beta edges """
            # beta_type is number of new nodes to attach to of type node_type
            beta_type = ((X_in_now_beta__batch[:, node_type].exp() - 1) * scale).to(
                torch.int
            )
            _, arg_log_p_beta_type = torch.topk(
                log_p_beta,
                k=min(beta_type.max(), log_p_beta.shape[0]),
                dim=0,
                sorted=True,
            )
            bar.set_description(f"beta_type: {beta_type.max()}")

            selected = topk_mask(arg_log_p_beta_type, beta_type)

            beta_edges = torch.stack(
                [
                    torch.arange(N, device=device)[node_type_mask[node_type]][
                        selected[:, 0]
                    ],
                    node_ids__batch[
                        selected[:, 1]
                    ],  # Target nodes, offset by batch start
                ]
            )

            new_edge_index.append(beta_edges)
            beta_attr = torch.stack(
                [
                    torch.ones((beta_edges.shape[1]), device=device, dtype=torch.int),
                    node_type__type_indices[beta_edges[0]],
                    node_type__type_indices[beta_edges[1]],
                ],
                dim=1,
            )
            new_edge_attr.append(beta_attr)

            """ --- Existing edges --- """

            for edge_type in torch.arange(2 ** (tau - 1) - 1) + 1:
                # Get the edges that have this class
                edge_type__mask = edge_attr__in_batch[:, 0] == edge_type
                edge_type__edge_index = edge_index__in_batch[:, edge_type__mask]
                edge_type__edge_attr = edge_attr__in_batch[edge_type__mask]

                if edge_type__edge_index.shape[1] == 0:
                    continue

                type_to_keep = (
                    X_in_now_alpha__batch[
                        :, num_node_types * (edge_type - 1) + node_type
                    ].exp()
                    - 1
                ).to(torch.int)

                node_type__attaching = edge_type__edge_attr[:, 1].to(torch.int)  # TODO
                log_p_alpha = (
                    (
                        X_out_now_alpha[
                            edge_type__edge_index[0],
                            num_node_types * (edge_type - 1) + node_type__attaching,
                        ].exp()
                        - 1
                    )
                    / (
                        X_out_prev[
                            edge_type__edge_index[0],
                            num_node_types * (edge_type - 1) + node_type__attaching,
                        ].exp()
                        - 1
                    ).clamp(min=1e-6)
                ).log()

                kept_edge_indices = sample_neighbors(
                    edge_type__edge_index[1] - node_ids__batch.min(),
                    log_p_alpha,
                    type_to_keep,
                )
                # Convert indices to boolean mask
                kept_edge_mask = torch.zeros(
                    edge_type__edge_index.shape[1],
                    dtype=torch.bool,
                    device=device,
                )
                kept_edge_mask[kept_edge_indices] = True

                new_edge_index.append(edge_type__edge_index)
                edge_type__edge_attr[kept_edge_mask, 0] = (
                    edge_type__edge_attr[kept_edge_mask, 0] * 2 + 1
                )
                edge_type__edge_attr[~kept_edge_mask, 0] = (
                    edge_type__edge_attr[~kept_edge_mask, 0] * 2
                )
                new_edge_attr.append(edge_type__edge_attr)

        """ Reweight the probability of beta later """
        # # Scatter add on the selected edges
        # attachment_counts[:, 2**k - 1 + 2 ** (k - 1) - 1] -= scatter_add(
        #     torch.ones_like(selected[:, 0]),
        #     selected[:, 0],
        #     dim=0,
        #     dim_size=next_net_log.shape[0],
        # )
        # attachment_counts = torch.clamp(attachment_counts, min=0)

        # new_edge_index.append(beta_edges)
        # new_edge_attr.append(torch.ones((beta_edges.shape[1], 1)))

        # # We have 2**(tau-1) - 1 types of edges from 1 to 2**(tau-1)
        # We have num_node_types types of nodes

    """ Combined the new edges"""
    next_edge_index = torch.cat(new_edge_index, dim=1).to(torch.int)
    next_edge_attr = torch.cat(new_edge_attr, dim=0).to(torch.int)

    # Check for self loops
    self_loops = next_edge_index[0] == next_edge_index[1]
    if debug:
        print(f"Found {self_loops.sum()} self loops")

    edge_attr_filter = next_edge_attr[:, 0] % 2 ** (tau - 1) > 0

    next_edge_attr_filtered = next_edge_attr[edge_attr_filter].clone()
    next_edge_attr_filtered[:, 0] = next_edge_attr_filtered[:, 0] % 2 ** (tau - 1)

    in_degree, out_degree = typed_degrees_general(
        next_edge_index[:, edge_attr_filter],
        next_edge_attr_filtered,
        num_nodes=X.shape[0],
        num_edge_types=2 ** (tau - 1) - 1,
        num_node_types=num_node_types,
    )

    X_in_prev[:] = torch.log(in_degree + 1)
    X_out_prev[:] = torch.log(out_degree + 1)

    """ Inverse the edge index """
    next_edge_index[0] = shuffled_node_ids[next_edge_index[0]]
    next_edge_index[1] = shuffled_node_ids[next_edge_index[1]]

    X = X[shuffled_node_ids_inverse]

    # Clean up the network by removing dead nodes and updating degrees
    keep_mask = ~death_criteria_n_general(X, tau, num_node_types)
    # keep_degree = torch.ones_like(keep_degree)
    # keep_degree = torch.ones_like(keep_degree)
    if debug:
        print(f"Removing {((~keep_mask).sum() / X.shape[0]) * 100:.1f}% of nodes")
    next_edge_index, next_edge_attr = subgraph(
        keep_mask, next_edge_index, next_edge_attr, relabel_nodes=True
    )
    X = X[keep_mask]

    return (
        X,
        next_edge_index,
        next_edge_attr,
        keep_mask,
    )
