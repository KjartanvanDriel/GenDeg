import torch
from torch.distributions.gumbel import Gumbel


def keep_topk(
    edge_dst: torch.Tensor,
    scores: torch.Tensor,
    k_vec: torch.Tensor,
    num_nodes: int | None = None,
) -> torch.Tensor:
    """
    Return the edge IDs of the Top-k_i incoming edges for every node i.
    Works on CPU or CUDA, needs only PyTorch ≥ 2.0 + PyG ≥ 2.4.

    Args:
        edge_index: Tensor of shape [2, E] containing source and destination nodes
        scores: Tensor of shape [E] containing edge scores
        k_vec: Tensor of shape [N] containing number of edges to keep per node
        num_nodes: Optional number of nodes, inferred from edge_index if not provided
    """
    device = scores.device

    if num_nodes is None:
        num_nodes = int(torch.max(edge_dst).item()) + 1
    # -- 1)  two-pass stable sort -------------------------------------------
    perm1 = torch.argsort(scores, descending=True, stable=True)  # by value ↓
    dst1 = edge_dst[perm1]

    perm2 = torch.argsort(dst1, stable=True)  # by dst   ↑
    perm = perm1[perm2]  # final order
    dst = edge_dst[perm]

    # -- 2)  rank of every edge *inside its row* ----------------------------
    E = perm.size(0)
    row_change = torch.empty(E, dtype=torch.bool, device=device)
    row_change[0] = True
    row_change[1:] = dst[1:] != dst[:-1]
    row_start_marker = torch.where(
        row_change,
        torch.arange(E, device=device),
        torch.zeros(1, dtype=torch.long, device=device),
    )
    row_start_of_each = torch.cummax(row_start_marker, dim=0)[0]
    rank_in_row = torch.arange(E, device=device) - row_start_of_each

    # -- 3)  mask with the user-supplied k_i ---------------------------------
    keep_mask = rank_in_row < k_vec[dst]
    return perm[keep_mask]


def sample_neighbors(edge_dst, scores, k_vec, num_nodes=None):

    # We sample [E] Gumbel G(0),
    # and then sort the edges by the scores and the Gumbel samples

    gumbel = Gumbel(loc=torch.tensor(0.0, device=edge_dst.device), scale=torch.tensor(1.0, device=edge_dst.device))

    gumbel_samples = gumbel.sample(torch.Size([edge_dst.shape[0]]))

    edge_index_sorted = keep_topk(edge_dst, scores + gumbel_samples, k_vec)

    return edge_index_sorted


def test_gumbel_max_sampling():
    """
    Test that Gumbel-max sampling produces the expected categorical distribution.

    Tests:
    1. Output shape matches k_vec sum
    2. Each target node receives correct number of sampled edges
    3. All sampled edges exist in original edge_index
    4. Empirical sampling probabilities match softmax of scores
    """
    # Setup test case
    edge_index = torch.tensor([[0, 0, 1, 1, 2], [1, 2, 0, 2, 1]])
    scores = torch.tensor([0.9, 0.1, 0.8, 0.4, 0.7])
    k_vec = torch.tensor([1, 1, 1])  # Sample 1 edge per target node

    num_samples = 10000
    epsilon = 0.02  # Tolerance for probability comparison
    edge_counts = torch.zeros(edge_index.shape[1])

    for _ in range(num_samples):
        edge_dst = edge_index[1]
        sampled = sample_neighbors(edge_dst, scores, k_vec, num_nodes=3)

        # Verify output shape
        assert sampled.shape[0] == k_vec.sum()

        # Verify per-node edge counts
        for node_idx, expected_edges in enumerate(k_vec):
            dst_mask = edge_index[1, sampled] == node_idx
            assert dst_mask.sum() == expected_edges

        # Verify sampled edges exist in original graph
        edge_tuples = set(map(tuple, edge_index.t().tolist()))
        sampled_tuples = set(map(tuple, edge_index[:, sampled].t().tolist()))
        assert sampled_tuples.issubset(edge_tuples)

        edge_counts[sampled] += 1

    # Verify sampling distribution matches softmax probabilities
    for node_idx in range(len(k_vec)):
        node_mask = edge_index[1] == node_idx
        node_edges = torch.where(node_mask)[0]

        if len(node_edges) > 0:
            node_scores = scores[node_mask]
            expected_probs = torch.softmax(node_scores, dim=0)
            empirical_probs = edge_counts[node_edges] / num_samples
            assert torch.allclose(empirical_probs, expected_probs, atol=epsilon)


if __name__ == "__main__":
    import pytest, sys

    sys.exit(pytest.main([__file__]))
