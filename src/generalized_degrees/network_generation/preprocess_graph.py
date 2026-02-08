import torch

import torch.nn as nn


# from src.network_generation.transition_network import typed_degrees, death_criteria_n
from generalized_degrees.network_generation.transition_network import (
    typed_degrees_general,
    death_criteria_n_general,
    clean_network,
)


def preprocess_graph_general(
    node_types,
    links,
    tau,
    num_node_types,
    clean_pattern=True,
    num_nodes=None,
):
    # Get the edge index and the attributes
    edge_index = links[:2].to(torch.int64)
    edge_attr = links[2:].t()

    attr_mask = edge_attr[:, 0] // 2 > 0
    # First index of the edge_attr is the temporal signature
    # The second is the color of the out node, the third is the color of the in node

    # Remove self-loops and
    attr_mask = attr_mask & (edge_index[0] != edge_index[1])
    edge_index = edge_index[:, attr_mask]
    edge_attr = edge_attr[attr_mask]
    edge_attr[:, 0] = edge_attr[:, 0] // 2

    in_degree, out_degree = typed_degrees_general(
        edge_index,
        edge_attr,
        num_nodes=num_nodes if num_nodes is not None else None,
        num_edge_types=2 ** (tau - 1) - 1,
        num_node_types=num_node_types,
    )

    X = torch.zeros(
        out_degree.shape[0], num_node_types + num_node_types * 2 * (2**tau - 1)
    )
    X[:, :num_node_types] = nn.functional.one_hot(
        node_types, num_classes=num_node_types
    )
    X[:, num_node_types : num_node_types * (2 ** (tau - 1))] = torch.log(in_degree + 1)
    X[:, num_node_types * (2**tau) : num_node_types * (3 * 2 ** (tau - 1) - 1)] = (
        torch.log(out_degree + 1)
    )

    if clean_pattern:
        X, edge_index, edge_attr, new_index = clean_network(
            edge_index, edge_attr, death_criteria_n_general(X, num_node_types), X
        )
        return X, edge_index, edge_attr, new_index

    return X, edge_index, edge_attr, torch.ones(X.shape[0])


def preprocess_graph(
    links,
    k,
    clean_pattern=True,
    num_nodes=None,
):
    # Get the edge index and the attributes
    edge_index = links[:2].to(torch.int64)
    edge_attr = links[2:].t()

    attr_mask = edge_attr[:, 0] // 2 > 0

    # Remove self-loops and
    attr_mask = attr_mask & (edge_index[0] != edge_index[1])
    edge_index = edge_index[:, attr_mask]
    edge_attr = edge_attr[attr_mask] // 2

    out_degree, in_degree = typed_degrees(
        edge_index,
        edge_attr[:, 0],
        num_types=2 ** (k - 1) - 1,
        num_nodes=num_nodes if num_nodes is not None else None,
    )

    net = torch.zeros(out_degree.shape[0], 2 * (2**k - 1))
    net[:, : 2 ** (k - 1) - 1] = torch.log(in_degree + 1)
    net[:, 2**k - 1 : 2**k - 1 + 2 ** (k - 1) - 1] = torch.log(out_degree + 1)

    if clean_pattern:
        net, edge_index, edge_attr, new_index = clean_network(
            edge_index, edge_attr, death_criteria_n(net), net
        )
        return net, edge_index, edge_attr, new_index

    return net, edge_index, edge_attr, torch.ones(net.shape[0])
