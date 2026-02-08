import torch


@torch.no_grad()
def degree_knn_clustering(
    edge_index: torch.Tensor,
    num_nodes: int | None = None,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Return per-node degree, average nearest-neighbour degree and
    clustering coefficient for an undirected simple graph.

    Parameters
    ----------
    edge_index : LongTensor [2, E]
        Undirected COO edges (PyG style).  Duplicates / self-loops ignored.
    num_nodes : int, optional
        Vertex count.  Inferred if ``None``.
    dtype : torch.dtype, default=torch.float32
        Floating type of the output tensors.
    device : torch.device | str, optional
        Target device.  Defaults to ``edge_index.device``.

    Returns
    -------
    deg : Tensor [N]
        Degree of each node.
    knn : Tensor [N]
        Average nearest-neighbour degree (``nan`` if degree == 0).
    C : Tensor [N]
        Local clustering coefficient (``nan`` if degree < 2).
    """
    if device is None:
        device = edge_index.device
    if num_nodes is None:
        num_nodes = int(edge_index.max()) + 1

    # -------------------------------------------------------------- #
    # 1. clean, symmetric, loop-free edge list
    # -------------------------------------------------------------- #
    row, col = edge_index
    mask = row != col  # drop self-loops
    row, col = row[mask], col[mask]
    edge_index = torch.cat(
        [torch.stack([row, col]), torch.stack([col, row])], dim=1
    ).unique(dim=1)

    # -------------------------------------------------------------- #
    # 2. sparse adjacency (values = 1)
    # -------------------------------------------------------------- #
    A = torch.sparse_coo_tensor(
        edge_index,
        torch.ones(edge_index.size(1), dtype=dtype, device=device),
        size=(num_nodes, num_nodes),
        dtype=dtype,
        device=device,
    ).coalesce()

    # degree vector
    deg = torch.zeros(num_nodes, dtype=dtype, device=device)
    deg.index_add_(0, A.indices()[0], A.values())

    # -------------------------------------------------------------- #
    # 3. clustering coefficient
    # -------------------------------------------------------------- #
    A2 = torch.sparse.mm(A, A)
    t_i2 = A2.mul(A).sum(dim=1).to_dense()  # 2 × triangles per node
    C = torch.where(
        deg > 1,
        t_i2 / (deg * (deg - 1)),
        torch.full((num_nodes,), float("nan"), dtype=dtype, device=device),
    )

    # -------------------------------------------------------------- #
    # 4. average nearest-neighbour degree
    #     knn = (A · deg) / deg
    # -------------------------------------------------------------- #
    sum_neigh_deg = torch.sparse.mm(A, deg.unsqueeze(1)).squeeze(1)
    knn = torch.where(
        deg > 0,
        sum_neigh_deg / deg,
        torch.full((num_nodes,), float("nan"), dtype=dtype, device=device),
    )

    return deg, knn, C


import torch


@torch.no_grad()
def directed_stats_clustering_all(
    edge_index: torch.Tensor,
    num_nodes: int | None = None,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,  # deg_in,  deg_out
    torch.Tensor,
    torch.Tensor,  # knn_in_out, knn_out_in
    torch.Tensor,
    torch.Tensor,  # knn_out_out, knn_in_in
    torch.Tensor,  # C
]:
    """
    In-degree, out-degree, four KNN-style averages, and an undirected
    clustering coefficient for a *directed* simple graph.

    Returned tensors
    ----------------
    deg_in : Tensor [N]
        In-degree.
    deg_out : Tensor [N]
        Out-degree.

    knn_in_out : Tensor [N]
        ⟨out-degree of **incoming** neighbours⟩ (``nan`` if in-deg == 0).

    knn_out_in : Tensor [N]
        ⟨in-degree of **outgoing** neighbours⟩ (``nan`` if out-deg == 0).

    knn_out_out : Tensor [N]
        ⟨out-degree of **outgoing** neighbours⟩ (``nan`` if out-deg == 0).

    knn_in_in : Tensor [N]
        ⟨in-degree of **incoming** neighbours⟩ (``nan`` if in-deg == 0).

    C : Tensor [N]
        Undirected local clustering coefficient (``nan`` if undirected
        degree < 2).  Every directed edge is treated as an undirected edge.
    """
    # -------------------------- housekeeping -------------------------- #
    if device is None:
        device = edge_index.device
    if num_nodes is None:
        num_nodes = int(edge_index.max()) + 1

    # --------------------------- clean edges -------------------------- #
    src, dst = edge_index
    mask = src != dst  # drop self-loops
    src, dst = src[mask], dst[mask]
    edge_index_dir = torch.stack([src, dst], dim=0).unique(dim=1)  # drop dups

    # --------------------- build sparse adjacency --------------------- #
    ones = torch.ones(edge_index_dir.size(1), dtype=dtype, device=device)
    A_dir = torch.sparse_coo_tensor(
        edge_index_dir, ones, (num_nodes, num_nodes), dtype=dtype, device=device
    ).coalesce()

    # --------------------------- degrees ------------------------------ #
    deg_out = torch.zeros(num_nodes, dtype=dtype, device=device)
    deg_out.index_add_(0, edge_index_dir[0], ones)

    deg_in = torch.zeros(num_nodes, dtype=dtype, device=device)
    deg_in.index_add_(0, edge_index_dir[1], ones)

    # ------------------------- KNN averages --------------------------- #
    # incoming → something
    sum_in_neigh_out_deg = torch.sparse.mm(A_dir.t(), deg_out.unsqueeze(1)).squeeze(1)
    knn_in_out = torch.where(
        deg_in > 0,
        sum_in_neigh_out_deg / deg_in,
        torch.full((num_nodes,), float("nan"), dtype=dtype, device=device),
    )

    sum_in_neigh_in_deg = torch.sparse.mm(A_dir.t(), deg_in.unsqueeze(1)).squeeze(1)
    knn_in_in = torch.where(
        deg_in > 0,
        sum_in_neigh_in_deg / deg_in,
        torch.full((num_nodes,), float("nan"), dtype=dtype, device=device),
    )

    # outgoing → something
    sum_out_neigh_in_deg = torch.sparse.mm(A_dir, deg_in.unsqueeze(1)).squeeze(1)
    knn_out_in = torch.where(
        deg_out > 0,
        sum_out_neigh_in_deg / deg_out,
        torch.full((num_nodes,), float("nan"), dtype=dtype, device=device),
    )

    sum_out_neigh_out_deg = torch.sparse.mm(A_dir, deg_out.unsqueeze(1)).squeeze(1)
    knn_out_out = torch.where(
        deg_out > 0,
        sum_out_neigh_out_deg / deg_out,
        torch.full((num_nodes,), float("nan"), dtype=dtype, device=device),
    )

    # --------------------- undirected clustering ---------------------- #
    edge_index_undir = torch.cat(
        [edge_index_dir, edge_index_dir.flip(0)], dim=1
    ).unique(dim=1)

    A = torch.sparse_coo_tensor(
        edge_index_undir,
        torch.ones(edge_index_undir.size(1), dtype=dtype, device=device),
        (num_nodes, num_nodes),
        dtype=dtype,
        device=device,
    ).coalesce()

    deg_undir = torch.zeros(num_nodes, dtype=dtype, device=device)
    deg_undir.index_add_(0, A.indices()[0], A.values())

    A2 = torch.sparse.mm(A, A)  # A²
    t_i2 = A2.mul(A).sum(dim=1).to_dense()  # 2 × triangles
    C = torch.where(
        deg_undir > 1,
        t_i2 / (deg_undir * (deg_undir - 1)),
        torch.full((num_nodes,), float("nan"), dtype=dtype, device=device),
    )

    # --------------------------- clean edges -------------------------- #
    src, dst = edge_index
    mask = src != dst  # drop self-loops
    src, dst = src[mask], dst[mask]
    edge_index_dir = torch.stack([src, dst], dim=0).unique(dim=1)  # drop dups

    # --------------------- build sparse adjacency --------------------- #
    ones = torch.ones(edge_index_dir.size(1), dtype=dtype, device=device)
    A_dir = torch.sparse_coo_tensor(
        edge_index_dir, ones, (num_nodes, num_nodes), dtype=dtype, device=device
    ).coalesce()

    A2 = torch.sparse.mm(A_dir, A_dir)  # A²
    A3 = torch.sparse.mm(A_dir, A2)  # A³

    return (
        deg_in,
        deg_out,
        knn_in_out,
        knn_out_in,
        knn_out_out,
        knn_in_in,
        C,
    )


@torch.no_grad()
def directed_stats_clustering(
    edge_index: torch.Tensor,
    num_nodes: int | None = None,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    In-degree, out-degree, two KNN-style averages, and an undirected
    clustering coefficient for a *directed* simple graph.

    Parameters
    ----------
    edge_index : LongTensor [2, E]
        Directed COO edges (row = src, col = dst).
        Duplicates & self-loops are ignored.
    num_nodes : int, optional
        Node count.  Inferred if ``None``.
    dtype : torch.dtype, default=torch.float32
        Output dtype.
    device : torch.device | str, optional
        Target device.  Defaults to ``edge_index.device``.

    Returns
    -------
    deg_in : Tensor [N]
        In-degree.
    deg_out : Tensor [N]
        Out-degree.
    knn_in_out : Tensor [N]
        ⟨out-degree of incoming neighbours⟩ (``nan`` if in-deg == 0).
    knn_out_in : Tensor [N]
        ⟨in-degree of outgoing neighbours⟩ (``nan`` if out-deg == 0).
    C : Tensor [N]
        Undirected local clustering coefficient (``nan`` if undirected
        degree < 2).  Every directed edge is treated as an undirected edge.
    """
    if device is None:
        device = edge_index.device
    if num_nodes is None:
        num_nodes = int(edge_index.max()) + 1

    # ------------------------------------------------------------------ #
    # 1.  Clean directed edge list
    #     – drop self-loops
    #     – drop duplicate directed edges
    # ------------------------------------------------------------------ #
    src, dst = edge_index
    mask = src != dst
    src, dst = src[mask], dst[mask]

    edge_index_dir = torch.stack([src, dst], dim=0).unique(dim=1)

    # ------------------------------------------------------------------ #
    # 2.  Sparse directed adjacency  A_dir
    # ------------------------------------------------------------------ #
    ones = torch.ones(edge_index_dir.size(1), dtype=dtype, device=device)
    A_dir = torch.sparse_coo_tensor(
        edge_index_dir,
        ones,
        size=(num_nodes, num_nodes),
        dtype=dtype,
        device=device,
    ).coalesce()

    # in- & out-degree
    deg_out = torch.zeros(num_nodes, dtype=dtype, device=device)
    deg_out.index_add_(0, edge_index_dir[0], ones)

    deg_in = torch.zeros(num_nodes, dtype=dtype, device=device)
    deg_in.index_add_(0, edge_index_dir[1], ones)

    # ------------------------------------------------------------------ #
    # 3.  KNN-style averages
    #     – avg out-deg of incoming neighbours
    #       knn_in_out = (A_dirᵀ · deg_out) / deg_in
    #     – avg in-deg of outgoing neighbours
    #       knn_out_in = (A_dir · deg_in) / deg_out
    # ------------------------------------------------------------------ #
    sum_in_neigh_out_deg = torch.sparse.mm(A_dir.t(), deg_out.unsqueeze(1)).squeeze(1)
    knn_in_out = torch.where(
        deg_in > 0,
        sum_in_neigh_out_deg / deg_in,
        torch.full((num_nodes,), float("nan"), dtype=dtype, device=device),
    )

    sum_out_neigh_in_deg = torch.sparse.mm(A_dir, deg_in.unsqueeze(1)).squeeze(1)
    knn_out_in = torch.where(
        deg_out > 0,
        sum_out_neigh_in_deg / deg_out,
        torch.full((num_nodes,), float("nan"), dtype=dtype, device=device),
    )

    # ------------------------------------------------------------------ #
    # 4.  Undirected clustering: symmetrise & count wedges
    # ------------------------------------------------------------------ #
    edge_index_undir = torch.cat(
        [edge_index_dir, edge_index_dir.flip(0)], dim=1
    ).unique(dim=1)

    A = torch.sparse_coo_tensor(
        edge_index_undir,
        torch.ones(edge_index_undir.size(1), dtype=dtype, device=device),
        size=(num_nodes, num_nodes),
        dtype=dtype,
        device=device,
    ).coalesce()

    deg_undir = torch.zeros(num_nodes, dtype=dtype, device=device)
    deg_undir.index_add_(0, A.indices()[0], A.values())

    A2 = torch.sparse.mm(A, A)  #  A²
    t_i2 = A2.mul(A).sum(dim=1).to_dense()  # 2×triangles
    C = torch.where(
        deg_undir > 1,
        t_i2 / (deg_undir * (deg_undir - 1)),
        torch.full((num_nodes,), float("nan"), dtype=dtype, device=device),
    )

    return deg_in, deg_out, knn_in_out, knn_out_in, C
