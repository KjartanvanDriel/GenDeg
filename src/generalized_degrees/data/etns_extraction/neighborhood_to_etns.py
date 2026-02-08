import numba
import numpy as np
import pandas as pd
import polars as pl
from itertools import product

from numba.typed import Dict


def generate_bitstrings(n):
    if n == 0:
        return [()]
    # we reverse the order of the bitstring to match the order of the ET
    return [tuple(int(b) for b in seq) for seq in product("01", repeat=n)][::]


def get_tuple_typed_dict(n):
    d = Dict()
    for i, s in enumerate(generate_bitstrings(n)):
        d[s] = i

    return d


# for further expansion, we first need to modify the convention of the tuple_dict
@numba.njit
def to_k_vector_numba(vec):
    """
    Efficiently convert a matrix to a vector representation of the link types using Numba.

    Args:
        vec (np.ndarray): Input matrix of shape (n, k) where n is the number of firms and k is the window size

    Returns:
        np.ndarray: Vector of shape (n) where n is the number of firms
    """
    # Create a mask for non-zero rows
    row_sums = np.sum(vec, axis=1)

    # we map each row onto the link type using a dictionary
    out = np.zeros(vec.shape[0], dtype=np.int64)
    for i in range(vec.shape[0]):
        if row_sums[i] > 0:
            # Convert row to integer by treating it as a binary number
            # This is much more efficient than using tuples as dictionary keys
            row_int = 0
            for j in range(vec.shape[1]):
                row_int = (row_int << 1) | int(vec[i, j])
            out[i] = row_int

    return out


@numba.njit
def neighborhood_to_ETNSs_vector_numba_window(ids, dates, k, date_range):
    """
    Efficiently generate Ego Temporal Network Snapshots (ETNSs) using Numba.

    Args:
        ids (np.ndarray): Array of node IDs
        dates (np.ndarray): Array of dates
        k (int): Snapshot window size

    Returns:
        list: List of hashable ETNS representations
    """
    # Determine unique IDs and dates
    unique_ids = np.unique(ids)
    unique_dates = np.unique(dates)

    date_len = date_range[1] - date_range[0] + 1
    ego_network = np.zeros((len(unique_ids), date_len), dtype=np.int64)

    start_index = min(unique_dates) - date_range[0]
    if len(unique_dates) == 0:
        return

    # construct the ego network
    for i, id_val in enumerate(unique_ids):
        # Create a mask for the current ID
        id_mask = ids == id_val

        # Get the dates for this ID
        id_dates = dates[id_mask]

        # Map these dates to their positions in unique_dates
        # unique_date_indices = np.searchsorted(unique_dates, id_dates) + start_index
        date_indices = id_dates - date_range[0]

        # Set the corresponding positions to 1
        ego_network[i, date_indices] = 1

    out = np.zeros((ego_network.shape[0], ego_network.shape[1] - k + 1), dtype=np.int64)

    for i in range(ego_network.shape[1] - k + 1):  # iterate through the columns
        snapshot = ego_network[:, i : i + k]
        if np.sum(snapshot) > 0:
            # we use the date as the key for the dictionary
            out[:, i] = to_k_vector_numba(snapshot)

    return out


def neighborhood_to_ETNSs_vector(neighborhood, k, date_range):
    # This version will have window enabled by default
    # We return the vector and the firm ids

    categorical = pd.Categorical(neighborhood["id_neighbor"])
    ids = categorical.codes
    firm_ids = categorical.categories

    dates = neighborhood["date"]  # - min(neighborhood["date"])

    # Convert to numpy arrays for Numba processing
    ids_arr = np.asarray(ids)
    dates_arr = np.asarray(dates)

    # Call Numba-optimized function
    ETNS_vector = neighborhood_to_ETNSs_vector_numba_window(
        ids_arr, dates_arr, k, date_range
    )

    return ETNS_vector, firm_ids


def neighborhood_to_ETNSs_vector_polars(neighborhood, k, date_range):
    # This version will have window enabled by default
    # We return the vector and the firm ids

    # Get unique neighbor IDs and their categorical codes
    unique_neighbors = neighborhood.select("id_neighbor").unique()
    neighbor_to_code = pl.DataFrame(
        {
            "id_neighbor": unique_neighbors["id_neighbor"],
            "code": np.arange(0, len(unique_neighbors)),
        }
    )

    # Join codes back to original data
    with_codes = neighborhood.join(neighbor_to_code, on="id_neighbor", how="left")

    # Convert to numpy arrays for Numba processing
    ids_arr = with_codes.select("code").to_numpy().flatten()
    dates_arr = with_codes.select("date").to_numpy().flatten()
    firm_ids = unique_neighbors.select("id_neighbor").to_numpy().flatten()

    # Call Numba-optimized function
    ETNS_vector = neighborhood_to_ETNSs_vector_numba_window(
        ids_arr, dates_arr, k, date_range
    )

    return ETNS_vector, firm_ids


@numba.njit
def to_k_hashable_numba(vec):
    """
    Efficiently convert a matrix to a hashable string representation using Numba.

    Args:
        vec (np.ndarray): Input matrix

    Returns:
        str: Hashable string representation of non-zero rows
    """
    # Create a mask for non-zero rows
    row_sums = np.sum(vec, axis=1)

    # Initialize an empty list to store row strings
    row_strings = []

    # Iterate through rows and convert non-zero rows to string
    for i in range(vec.shape[0]):
        if row_sums[i] > 0:
            # Convert row to string
            row_str = "".join(map(str, vec[i].astype(np.int64)))
            row_strings.append(row_str)

    # Sort and join row strings
    if row_strings:
        sorted_rows = sorted(row_strings)
        return "".join(sorted_rows)

    return ""


@numba.njit
def neighborhood_to_ETNSs_numba(ids, dates, k, date_range):
    """
    Efficiently generate Ego Temporal Network Snapshots (ETNSs) using Numba.

    Args:
        ids (np.ndarray): Array of node IDs
        dates (np.ndarray): Array of dates
        k (int): Snapshot window size

    Returns:
        list: List of hashable ETNS representations
    """
    # Determine unique IDs and dates
    unique_ids = np.unique(ids)
    unique_dates = np.unique(dates)

    date_len = date_range[1] - date_range[0] + 1
    ego_network = np.zeros((len(unique_ids), date_len), dtype=np.int64)

    start_index = min(unique_dates) - date_range[0]
    if len(unique_dates) == 0:
        return

    for i, id_val in enumerate(unique_ids):
        # Create a mask for the current ID
        id_mask = ids == id_val

        # Get the dates for this ID
        id_dates = dates[id_mask]

        # Map these dates to their positions in unique_dates
        # unique_date_indices = np.searchsorted(unique_dates, id_dates) + start_index
        date_indices = id_dates - date_range[0]

        # Set the corresponding positions to 1
        ego_network[i, date_indices] = 1

    # Generate ETNSs
    ETNSs = []
    for i in range(ego_network.shape[1] - k + 1):  # iterate through the columns
        snapshot = ego_network[:, i : i + k]
        if np.sum(snapshot) > 0:
            # we use the date as the key for the dictionary
            ETNSs.append(to_k_hashable_numba(snapshot))

    return ETNSs


@numba.njit
def neighborhood_to_ETNSs_numba_window(ids, dates, k, date_range):
    """
    Efficiently generate Ego Temporal Network Snapshots (ETNSs) using Numba.

    Args:
        ids (np.ndarray): Array of node IDs
        dates (np.ndarray): Array of dates
        k (int): Snapshot window size

    Returns:
        list: List of hashable ETNS representations
    """
    # Determine unique IDs and dates
    unique_ids = np.unique(ids)
    unique_dates = np.unique(dates)

    date_len = date_range[1] - date_range[0] + 1
    ego_network = np.zeros((len(unique_ids), date_len), dtype=np.int64)

    start_index = min(unique_dates) - date_range[0]
    if len(unique_dates) == 0:
        return

    for i, id_val in enumerate(unique_ids):
        # Create a mask for the current ID
        id_mask = ids == id_val

        # Get the dates for this ID
        id_dates = dates[id_mask]

        # Map these dates to their positions in unique_dates
        # unique_date_indices = np.searchsorted(unique_dates, id_dates) + start_index
        date_indices = id_dates - date_range[0]

        # Set the corresponding positions to 1
        ego_network[i, date_indices] = 1

    # Generate ETNSs
    ETNSs = {}
    for i in range(ego_network.shape[1] - k + 1):  # iterate through the columns
        snapshot = ego_network[:, i : i + k]
        if np.sum(snapshot) > 0:
            # we use the date as the key for the dictionary
            ETNSs[date_range[0] + i] = to_k_hashable_numba(snapshot)

    return ETNSs


def neighborhood_to_ETNSs(neighborhood, k, date_range, window=False, file=None):
    """
    Wrapper function to prepare data for Numba-optimized ETNS generation.

    Args:
        neighborhood (pd.DataFrame): DataFrame with 'id_neighbor' and 'date' columns
        k (int): Snapshot window size
        file (optional): Not used in this implementation

    Returns:
        list: List of hashable ETNS representations
    """
    # Convert categorical data to numeric codes
    ids = pd.Categorical(neighborhood["id_neighbor"]).codes

    dates = neighborhood["date"]  # - min(neighborhood["date"])

    # Convert to numpy arrays for Numba processing
    ids_arr = np.asarray(ids)
    dates_arr = np.asarray(dates)

    # Call Numba-optimized function
    if window:
        ETNS = neighborhood_to_ETNSs_numba_window(ids_arr, dates_arr, k, date_range)
    else:
        ETNS = neighborhood_to_ETNSs_numba(ids_arr, dates_arr, k, date_range)

    return ETNS
