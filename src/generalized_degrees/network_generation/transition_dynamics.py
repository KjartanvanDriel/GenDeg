"""
Transition dynamics

Here we define the transition dynamics for the network.
- Individual node transitions given n (possibly in log space), alpha, beta
\vec{n}_{t+1} = T(\vec{\alpha})\vec{n}_t + N(\beta)=\begin{bmatrix}
0 & \alpha_{10} & 0 \\
1 - \alpha_{01} & 0 & 1 - \alpha_{11} \\
\alpha_{01} & 0 & \alpha_{11}
\end{bmatrix} \vec{n}_t + \begin{bmatrix}
\beta \\
0 \\
0
\end{bmatrix}
- Network transitions given the node transitions (TODO)
"""

# TODO: change the name

import torch
from generalized_degrees.network_generation.transition_network import get_slices


def node_transition(n, alpha_beta, log1p_space=True):
    """
    Transition the node.

    We assume a transition k =2 for now

    # Array index mapping to pattern index:
    # 0 -> 11 (pattern index)
    # 1 -> 10 (pattern index)
    # 2 -> 01 (pattern index)

    # 3 -> beta
    """
    # len(n) = 2**k -1
    # k = np.log2(len(n) + 1)

    if log1p_space:
        n = torch.exp(n) - 1

    # transition matrix
    T = torch.tensor(
        [
            [alpha_beta[0], 0, alpha_beta[2]],
            [1 - alpha_beta[0], 0, 1 - alpha_beta[2]],
            [0, alpha_beta[1], 0],
        ],
        dtype=n.dtype,
        device=n.device,
    )

    b = torch.tensor(
        [0, 0, torch.exp(alpha_beta[3]) - 1], dtype=n.dtype, device=n.device
    )

    n_mat = (n + 1).unsqueeze(0).expand(3, -1)

    n_new = torch.floor(T * n_mat).sum(dim=1) + torch.floor(b)

    if log1p_space:
        n_new = torch.log1p(n_new)

    return n_new


def node_transition(n, alpha_beta, log1p_space=True):
    """
    Transition the node for general k.

    Parameters:
    -----------
    n : torch.Tensor
        Vector of length 2^k - 1 containing the current state
    alpha_beta : torch.Tensor
        Vector containing transition probabilities alpha_i for each bitstring i of length k-1,
        preceded by the beta parameter
    log1p_space : bool
        Whether input/output is in log1p space

    Returns:
    --------
    torch.Tensor
        Vector of length 2^k - 1 containing the next state
    """
    k = int(torch.log2(torch.tensor(len(n) + 1)))

    if log1p_space:
        n = torch.exp(n) - 1

    # Create transition matrix for general k
    T = torch.zeros((2**k - 1, 2**k - 1), dtype=n.dtype, device=n.device)

    for i in range(2**k - 1):
        one = (i + 1) * 2 % 2**k
        zero = (i + 1) * 2 % 2**k - 1

        T[one, i] = alpha_beta[i + 1]
        if zero >= 0:
            T[zero, i] = 1 - alpha_beta[i + 1]

    # Add birth rate beta
    b = torch.zeros(2**k - 1, dtype=n.dtype, device=n.device)
    b[0] = torch.exp(alpha_beta[0]) - 1 if log1p_space else alpha_beta[0]

    # Calculate next state
    n_mat = (n + 1).unsqueeze(0).expand(2**k - 1, -1)
    n_new = torch.floor(T * n_mat).sum(dim=1) + torch.floor(b)

    if log1p_space:
        n_new = torch.log1p(n_new)

    return n_new


def node_transition_general_reverse(n, alpha_beta, log1p_space=True):
    """
    Transition the node for general k.

    Parameters:
    -----------
    n : torch.Tensor
        Vector of length 2^k - 1 containing the current state
    alpha_beta : torch.Tensor
        Vector containing transition probabilities alpha_i for each bitstring i of length k-1,
        followed by beta parameter
    log1p_space : bool
        Whether input/output is in log1p space

    Returns:
    --------
    torch.Tensor
        Vector of length 2^k - 1 containing the next state
    """
    k = int(torch.log2(torch.tensor(len(n) + 1)))

    if log1p_space:
        n = torch.exp(n) - 1

    # Create transition matrix for general k
    T = torch.zeros((2**k - 1, 2**k - 1), dtype=n.dtype, device=n.device)

    for i in range(2**k - 1):
        one = (2**k - 1 - i) * 2 % 2**k + 1
        zero = (2**k - 1 - i) * 2 % 2**k
        one_i = 2**k - 1 - one
        zero_i = 2**k - 1 - zero

        T[one_i, i] = alpha_beta[i]
        if zero_i < 2**k - 1:
            T[zero_i, i] = 1 - alpha_beta[i]

    # Add birth rate beta
    b = torch.zeros(2**k - 1, dtype=n.dtype, device=n.device)
    b[-1] = torch.exp(alpha_beta[-1]) - 1 if log1p_space else alpha_beta[-1]

    # Calculate next state
    n_mat = (n + 1).unsqueeze(0).expand(2**k - 1, -1)
    n_new = torch.floor(T * n_mat).sum(dim=1) + torch.floor(b)

    if log1p_space:
        n_new = torch.log1p(n_new)

    return n_new


def build_tree_indices_general(tau, num_node_types, device):
    """Pre-compute child indices for all internal nodes."""
    M = 2 ** (tau - 1) - 1
    idx = torch.arange(M, device=device)
    child_one = ((idx + 1) * 2) % (2 ** (tau - 1))  # right child
    child_zero = child_one - 1  # left child
    child_zero[child_zero < 0] = -num_node_types

    child_one = torch.repeat_interleave(
        child_one, num_node_types, dim=0
    ) * num_node_types + torch.arange(num_node_types, device=device).repeat(M)
    child_zero = torch.repeat_interleave(
        child_zero, num_node_types, dim=0
    ) * num_node_types + torch.arange(num_node_types, device=device).repeat(M)

    return child_one.long(), child_zero.long()


def node_transition_general(
    X_in_prev,
    X_in_beta_now,
    X_in_alpha_now,
    X_out_prev,
    X_out_beta_now,
    X_out_alpha_now,
    num_node_types,
    tau,
    log1p_space=True,
):
    """
    This function implements transitions on binary trees represented as bitstrings.
    For a tree of depth k, nodes are represented as bitstrings of length up to k.

    The transition dynamics work as follows:
    - For a node with bitstring i = (i1,i2,...,in):
        * With probability alpha_i, it transitions to i[:-1] || 1
          (parent's bits concatenated with 1)
        * With probability (1-alpha_i), it transitions to i[:-1] || 0
          (parent's bits concatenated with 0)

    For example, with k=3:
    - Node 011 can transition to:
        * 01||1 = 011 with probability alpha_01
        * 01||0 = 010 with probability (1-alpha_01)

    The transition matrix T(alpha) for a given alpha can be written as:
    T(alpha)_{i,j} = delta_{j,i[:-1]||1} * alpha_{i[:-1]} + delta_{j,i[:-1]||0} * (1-alpha_{i[:-1]})

    where:
    - i,j are bitstrings of length 2^k-1
    - delta_{a,b} is the Kronecker delta (1 if a=b, 0 otherwise)
    - || denotes concatenation
    - i[:-1] is the bitstring without its last element

    Parameters:
    -----------
    n_log : torch.Tensor
        Current state tensor in log space, shape (B, M) where M = 2^k-1
    alpha_beta : torch.Tensor
        Transition probabilities and birth rate, shape (B, M+1)
    child_one : torch.Tensor
        Pre-computed indices for right children
    child_zero : torch.Tensor
        Pre-computed indices for left children
    log1p_space : bool
        Whether input/output is in log1p space
    """
    """Batched node transition."""

    # Child contributions
    child_one, child_zero = build_tree_indices_general(
        tau, num_node_types, X_in_prev.device
    )

    contrib_in_one = X_in_alpha_now.exp() - 1
    contrib_in_zero = X_in_prev.exp() - X_in_alpha_now.exp()

    contrib_out_one = X_out_alpha_now.exp() - 1
    contrib_out_zero = X_out_prev.exp() - X_out_alpha_now.exp()

    child_one[child_one < 0] = -1
    child_zero[child_zero < 0] = -1
    contrib_in_one[:, child_one < 0] = 0
    contrib_in_zero[:, child_zero < 0] = 0
    contrib_out_one[:, child_one < 0] = 0
    contrib_out_zero[:, child_zero < 0] = 0
    child_one[child_one < 0] = 0
    child_zero[child_zero < 0] = 0

    # Aggregate results

    X_in_new = torch.zeros_like(X_in_prev)
    X_out_new = torch.zeros_like(X_out_prev)

    child_one_idx = child_one.unsqueeze(0).expand(X_in_new.shape[0], -1)
    child_zero_idx = child_zero.unsqueeze(0).expand(X_in_new.shape[0], -1)

    X_in_new.scatter_add_(1, child_one_idx, contrib_in_one)
    X_in_new.scatter_add_(1, child_zero_idx, contrib_in_zero)

    X_out_new.scatter_add_(1, child_one_idx, contrib_out_one)
    X_out_new.scatter_add_(1, child_zero_idx, contrib_out_zero)

    # entering nodes
    X_in_new[:, :num_node_types] += X_in_beta_now.exp() - 1
    X_out_new[:, :num_node_types] += X_out_beta_now.exp() - 1

    return (
        torch.log1p(X_in_new) if log1p_space else X_in_new,
        torch.log1p(X_out_new) if log1p_space else X_out_new,
    )


def build_tree_indices(k, device):
    """Pre-compute child indices for all internal nodes."""
    M = 2 ** (k - 1) - 1
    idx = torch.arange(M, device=device)
    child_one = ((idx + 1) * 2) % (2**k)  # right child
    child_zero = child_one - 1  # left child
    child_zero[child_zero < 0] = -1
    return child_one.long(), child_zero.long()


def node_transition_batch(k, alpha_beta, child_one, child_zero, log1p_space=True):
    """Compute the next state of a binary tree using transition dynamics.

    This function implements transitions on binary trees represented as bitstrings.
    For a tree of depth k, nodes are represented as bitstrings of length up to k.

    The transition dynamics work as follows:
    - For a node with bitstring i = (i1,i2,...,in):
        * With probability alpha_i, it transitions to i[:-1] || 1
          (parent's bits concatenated with 1)
        * With probability (1-alpha_i), it transitions to i[:-1] || 0
          (parent's bits concatenated with 0)

    For example, with k=3:
    - Node 011 can transition to:
        * 01||1 = 011 with probability alpha_01
        * 01||0 = 010 with probability (1-alpha_01)

    The transition matrix T(alpha) for a given alpha can be written as:
    T(alpha)_{i,j} = delta_{j,i[:-1]||1} * alpha_{i[:-1]} + delta_{j,i[:-1]||0} * (1-alpha_{i[:-1]})

    where:
    - i,j are bitstrings of length 2^k-1
    - delta_{a,b} is the Kronecker delta (1 if a=b, 0 otherwise)
    - || denotes concatenation
    - i[:-1] is the bitstring without its last element

    Parameters:
    -----------
    n_log : torch.Tensor
        Current state tensor in log space, shape (B, M) where M = 2^k-1
    alpha_beta : torch.Tensor
        Transition probabilities and birth rate, shape (B, M+1)
    child_one : torch.Tensor
        Pre-computed indices for right children
    child_zero : torch.Tensor
        Pre-computed indices for left children
    log1p_space : bool
        Whether input/output is in log1p space
    """
    """Batched node transition."""
    n = torch.exp(k) - 1 if log1p_space else k.clone()
    B, M = n.shape
    alpha = alpha_beta[:, 1:]  # (B, M)
    beta = alpha_beta[:, 0]  # (B,)
    n_int = n + 1

    # Child contributions
    child_one_idx = child_one.unsqueeze(0).expand(B, -1)
    child_zero_idx = child_zero.unsqueeze(0).expand(B, -1)

    contrib_one = torch.floor(n_int * alpha)
    contrib_zero = torch.floor(n_int * (1 - alpha))

    contrib_one.masked_fill_(child_one_idx < 0, 0)
    contrib_zero.masked_fill_(child_zero_idx < 0, 0)

    # Aggregate results
    n_new = n_int.new_zeros(B, M)
    n_new.scatter_add_(1, child_one_idx.clamp(min=0), contrib_one)
    n_new.scatter_add_(1, child_zero_idx.clamp(min=0), contrib_zero)

    births = torch.exp(beta) - 1 if log1p_space else beta
    n_new[:, 0] += torch.floor(births)

    return torch.log1p(n_new) if log1p_space else n_new
