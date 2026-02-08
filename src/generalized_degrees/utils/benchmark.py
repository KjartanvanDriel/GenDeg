import torch
from typing import Tuple


@torch.no_grad()
def directed_configuration_model(
    in_deg: torch.Tensor,  # 1-D, non-negative ints
    out_deg: torch.Tensor,  # 1-D, non-negative ints
    *,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """
    Sample a directed multigraph with the given in/out-degree sequence
    (a.k.a. the directed configuration model).

    Returns
    -------
    edge_index : LongTensor [2, E]
        COO list of directed edges (src = row, dst = col).
        Multi-edges and self-loops are allowed.
    """
    # ---------------- sanity checks ----------------
    if in_deg.shape != out_deg.shape:
        raise ValueError("in_deg and out_deg must have the same shape")
    if (in_deg < 0).any() or (out_deg < 0).any():
        raise ValueError("degrees must be non-negative")
    M_in = int(in_deg.sum())
    M_out = int(out_deg.sum())
    if M_in != M_out:
        raise ValueError(
            f"∑in_deg ({M_in}) ≠ ∑out_deg ({M_out}); " "sequence is not graphical"
        )

    N = in_deg.numel()
    if device is None:
        device = in_deg.device

    # ---------------- build stub lists -------------
    src_nodes = torch.repeat_interleave(torch.arange(N, device=device), out_deg)
    dst_nodes = torch.repeat_interleave(torch.arange(N, device=device), in_deg)

    # random matching of stubs
    perm = torch.randperm(M_in, generator=generator, device=device)
    dst_nodes = dst_nodes[perm]

    edge_index = torch.stack([src_nodes, dst_nodes], dim=0).to(torch.long)

    # remove self-loops
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]

    # Get unique edges by removing duplicates
    edge_index = edge_index.unique(dim=1)

    return edge_index


# ---------------- example ----------------
if __name__ == "__main__":
    N = 5
    out_seq = torch.tensor([2, 0, 1, 1, 0])
    in_seq = torch.tensor([1, 1, 1, 0, 1])

    g = directed_configuration_model(in_seq, out_seq)
    print(g)  # shape [2, E]

import torch
from typing import Tuple


@torch.no_grad()
def directed_soft_configuration_model(
    in_deg: torch.Tensor,  # 1-D non-neg ints / floats
    out_deg: torch.Tensor,  # same shape as in_deg
    *,
    poisson: bool = False,  # False → Bernoulli (0/1 edges)
    allow_self_loops: bool = True,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """
    Directed “soft” configuration model.
    Each pair (i, j) receives an independent edge-count:

        ▸ Poisson(λ_ij)   if poisson=True      (multigraph)
        ▸ Bernoulli(p_ij) if poisson=False     (simple digraph)

    with     λ_ij = out_deg[i] · in_deg[j] / M
         or  p_ij = min(1, λ_ij)            (Chung-Lu style clip)

    Parameters
    ----------
    in_deg, out_deg
        Target *expected* in/out degrees (same length N).
    poisson : bool
        Choose Poisson multigraph (default) or clipped Bernoulli.
    allow_self_loops : bool
        Keep or drop i→i edges.
    generator : torch.Generator, optional
        For reproducible randomness.
    device : torch.device | str, optional
        Defaults to ``in_deg.device``.

    Returns
    -------
    edge_index : LongTensor [2, E]
        COO list of directed edges.  Parallel edges possible
        unless ``poisson=False``.
    """
    if in_deg.shape != out_deg.shape:
        raise ValueError("in_deg and out_deg must have the same shape")

    if device is None:
        device = in_deg.device

    in_deg = in_deg.to(device=device, dtype=torch.float32)
    out_deg = out_deg.to(device=device, dtype=torch.float32)
    M = float(out_deg.sum())

    if M <= 0:
        raise ValueError("degree sums must be positive")

    # --- expected edge intensity  λ_ij -----------------------------
    lam = torch.outer(out_deg, in_deg) / M  # shape [N, N]

    if not allow_self_loops:
        idx = torch.arange(lam.size(0), device=device)
        lam[idx, idx] = 0.0

    # --- sample edge counts ----------------------------------------
    if poisson:
        counts = torch.poisson(lam)  # float32
    else:
        probs = lam.clamp(max=1.0)
        counts = torch.bernoulli(probs)  # {0,1}
    counts = counts.to(torch.int64)

    # --- build COO edge list ---------------------------------------
    src, dst = counts.nonzero(as_tuple=True)
    mult = counts[src, dst]
    edge_src = torch.repeat_interleave(src, mult)
    edge_dst = torch.repeat_interleave(dst, mult)

    edge_index = torch.stack([edge_src, edge_dst], dim=0)
    return edge_index


# ---------------- demo ---------------------------------------------
if __name__ == "__main__":
    N = 4
    k_out = torch.tensor([3, 1, 2, 0])
    k_in = torch.tensor([1, 2, 2, 1])

    gen = torch.Generator().manual_seed(123)
    edge_ix = directed_soft_configuration_model(
        k_in, k_out, poisson=False, generator=gen
    )
    print(edge_ix)  # shape [2, E]
