# polars_etns_pipeline.py
import logging
import os
import time
import warnings
from typing import Iterable, Tuple

import numpy as np
import polars as pl
from tqdm import tqdm

logger = logging.getLogger(__name__)

# keep using your original helper for ETNS aggregation over neighborhoods
from generalized_degrees.data.etns_extraction.neighborhood_to_etns import (
    neighborhood_to_ETNSs_vector_polars,
)

warnings.filterwarnings("ignore")


"""
Polars-based ETNS extraction pipeline.

Assumptions (since we only have two source parquet files):
- "Active firms" = any firm that appears in the weights table (as customer or supplier) within date_range.
- 'date' is an integer YEAR (e.g., 2007..2015). If it's a POSIX timestamp, convert-to-year before filtering.
- We mirror the DuckDB pivot: counts of occurrences per (supplier_attr, link_type) for "in" and
  per (customer_attr, link_type) for "out", then map to i_*/i_*1 and o_*/o_*1 columns.

Outputs:
- links.parquet: (id_customer, id_supplier, date, link_type, customer_attr, supplier_attr)
- links_pivot.parquet: per-firm, per-date, the mapped i_* and o_* features + node_attr (as numeric class id)
"""


def classify_sector_to_attr(industry_sector: str, num_classes: int) -> str:
    if num_classes == 3:
        # P/G/NP as in your original
        if industry_sector and industry_sector[:1] in set("AB"):
            return "P"
        if industry_sector and industry_sector[:1] == "C":
            return "M"
        return "S"
    elif num_classes == 2:
        if industry_sector and industry_sector[:1] == "G":
            return "G"
        return "Rest"
    elif num_classes == 1:
        return "ALL"
    else:
        if industry_sector:
            return industry_sector[:1]
        return "Rest"
        return "ALL"


def get_active_firms_polars(
    weights_lf: pl.LazyFrame, date_range: Tuple[int, int]
) -> pl.DataFrame:
    # If your 'date' is a POSIX timestamp, replace this filter by:
    # weights_lf = weights_lf.with_columns(pl.col("date").dt.year().alias("year")).filter(
    #     pl.col("year").is_between(date_range[0], date_range[1])
    # )
    filt = weights_lf.filter(pl.col("date").is_between(date_range[0], date_range[1]))
    cust = filt.select(pl.col("id_target").alias("id_node"))
    supp = filt.select(pl.col("id_source").alias("id_node"))
    return pl.concat([cust, supp]).unique().sort("id_node").collect()


def compute_neighborhoods_for_chunk(
    weights_lf: pl.LazyFrame,
    chunk_node_ids: Iterable[str],
    date_range: Tuple[int, int],
    direction: str = "in",
) -> pl.DataFrame:
    ids_df = pl.DataFrame({"id_node": list(chunk_node_ids)})

    filt = weights_lf.filter(pl.col("date").is_between(date_range[0], date_range[1]))
    if direction == "in":
        # A firm's IN-neighborhood: links where firm is customer; neighbors are suppliers
        neigh = (
            filt.join(
                ids_df.lazy(), left_on="id_target", right_on="id_node", how="inner"
            )
            .select(
                pl.col("id_target").alias("id"),
                pl.col("id_source").alias("id_neighbor"),
                pl.col("date"),
            )
            .unique()
        )
    else:
        # OUT-neighborhood: links where firm is supplier; neighbors are customers
        neigh = (
            filt.join(
                ids_df.lazy(), left_on="id_source", right_on="id_node", how="inner"
            )
            .select(
                pl.col("id_source").alias("id"),
                pl.col("id_target").alias("id_neighbor"),
                pl.col("date"),
            )
            .unique()
        )
    return neigh.collect()


def extract_ETNS(
    weights_parquet: str = "data/tgbl-flight-v2/tgbl-flight_edgelist_v2.parquet",
    nodes_parquet: str = "data/tgbl-flight-v2/airport_node_feat_v2.parquet",
    output_dir: str = "data/tgbl-flight-v2/etns_polars_out",
    tau: int = 3,  # TODO
    attributes: Tuple[str, ...] = (
        "ALL",
    ),  # alternatives: ("Rest","G") or ("P","G","NP")
    date_range: Tuple[int, int] = (0, 1546318800 + 86400 * 3000),
    chunk_size: int = 1000,
    direction: str = "in",  # matches your call site
    columns_weights: Tuple[str, ...] = ("dst", "src", "timestamp"),
    columns_nodes: Tuple[str, ...] = ("airport_code", "type"),
    delta_date: int = 86400,
    change_date_range: bool = False,
):
    os.makedirs(output_dir, exist_ok=True)

    num_classes = len(attributes)
    TAU = 2**tau - 1

    # Load as Lazy for pushdown/projection
    if weights_parquet.endswith(".csv"):
        weights_lf = pl.scan_csv(weights_parquet).select(
            pl.col(columns_weights[0]).alias("id_target"),
            pl.col(columns_weights[1]).alias("id_source"),
            pl.col(columns_weights[2]).alias("date"),
        )
    else:
        weights_lf = pl.scan_parquet(weights_parquet).select(
            pl.col(columns_weights[0]).alias("id_target"),
            pl.col(columns_weights[1]).alias("id_source"),
            pl.col(columns_weights[2]).alias("date"),
        )

    if nodes_parquet is not None:
        firms_df = pl.read_parquet(nodes_parquet).select(
            pl.col(columns_nodes[0]).alias("id_node"),
            pl.col(columns_nodes[1]).alias("node_attr"),
        )
    else:
        firms_df = (
            pl.concat(
                [
                    weights_lf.select(pl.col("id_source").alias("id_node")),
                    weights_lf.select(pl.col("id_target").alias("id_node")),
                ],
                how="vertical",
            )
            .unique()
            .collect()
        ).with_columns(pl.lit(0).alias("node_attr"))

    weights_lf = weights_lf.with_columns(
        pl.col("date").truediv(delta_date).cast(pl.Int64)
    )

    date_range = (
        date_range
        if date_range
        else (
            weights_lf.select(
                pl.col("date").min().alias("min_date"),
                pl.col("date").max().alias("max_date"),
            )
            .collect()
            .select(["min_date", "max_date"])
            .row(0)
        )
    )

    # Active firms from weights (within date_range)
    active_df = get_active_firms_polars(weights_lf, date_range)
    node_ids = active_df["id_node"].to_list()
    N = len(node_ids)

    # Chunk the firms
    chunks = [node_ids[i : i + chunk_size] for i in range(0, N, chunk_size)]

    # Build links (id_customer, id_supplier, date, link_type) using your ETNS function
    link_rows = []
    t0 = time.time()
    bar = tqdm(chunks)
    for chunk in tqdm(chunks):
        neighborhoods = compute_neighborhoods_for_chunk(
            weights_lf, chunk, date_range, direction=direction
        )
        bar.set_description(f"Neighborhoods: {neighborhoods.height}")
        # group per id and feed to neighborhood_to_ETNSs_vector
        # that function expects a 2-col df (id_neighbor,date) per focal firm
        for node_id, sub in neighborhoods.group_by("id", maintain_order=False):
            nb = sub.select("id_neighbor", "date")  # function expects pandas-like
            if nb.is_empty():
                continue

            ETNS_matrix, nids = neighborhood_to_ETNSs_vector_polars(
                nb[["id_neighbor", "date"]],
                tau,
                date_range,
            )
            # ETNS_matrix shape: (num_neighbors, T) with counts; fids array aligns to axis 0
            nz_i, nz_t = np.nonzero(ETNS_matrix)
            if nz_i.size == 0:
                continue

            node_ids_nonzero = np.asarray(nids)[nz_i]
            dates_nonzero = nz_t + (date_range[0] + (tau - 1))
            link_types = ETNS_matrix[nz_i, nz_t].astype(int)

            # Append rows
            link_rows.extend(
                zip(
                    [node_id[0]] * len(node_ids_nonzero),
                    node_ids_nonzero.tolist(),
                    dates_nonzero.tolist(),
                    link_types.tolist(),
                )
            )

    links_df = pl.DataFrame(
        link_rows, schema=["id_target", "id_source", "date", "link_type"]
    )
    # links_df = links_df.with_columns(pl.col("date") * delta_date)
    if change_date_range:
        links_df = links_df.with_columns(pl.col("date") - pl.col("date").min() + 1)

    # Map node attributes (strings first, like in your DuckDB flow)
    # Build a tiny udf for clarity
    def sec_to_attr(col: pl.Series) -> pl.Series:
        return pl.Series([classify_sector_to_attr(x, num_classes) for x in col])

    firms_with_attr = firms_df.with_columns(
        pl.col("node_attr")
        .map_elements(lambda x: classify_sector_to_attr(x, num_classes))
        .alias("attr")
    ).select("id_node", "attr")

    links_df = (
        links_df.join(
            firms_with_attr, left_on="id_target", right_on="id_node", how="left"
        )
        .rename({"attr": "target_attr"})
        .join(firms_with_attr, left_on="id_source", right_on="id_node", how="left")
        .rename({"attr": "source_attr"})
    )

    # Persist links before pivoting (handy for inspection)
    """ MISSING """

    def make_pivot_key(df: pl.DataFrame, attr_col: str) -> pl.DataFrame:
        return df.with_columns(
            pl.concat_str(
                pl.col(attr_col),
                pl.lit("_"),
                pl.col("link_type").cast(pl.Utf8),
            ).alias("pivot_key")
        )

    # counts for IN: group by id_customer/date/supplier_attr/link_type
    counts_in = (
        links_df.group_by(["id_target", "date", "source_attr", "link_type"])
        .len()
        .rename({"len": "count"})
    )
    counts_in = make_pivot_key(counts_in, "source_attr")

    pivot_in = (
        counts_in.pivot(
            values="count",
            index=["id_target", "date"],
            columns="pivot_key",
            aggregate_function="sum",
        )
        .fill_null(0)
        .rename({"id_target": "id_node"})
    )

    # counts for OUT: group by id_supplier/date/customer_attr/link_type
    counts_out = (
        links_df.group_by(["id_source", "date", "target_attr", "link_type"])
        .len()
        .rename({"len": "count"})
    )
    counts_out = make_pivot_key(counts_out, "target_attr")

    pivot_out = (
        counts_out.pivot(
            values="count",
            index=["id_source", "date"],
            columns="pivot_key",
            aggregate_function="sum",
        )
        .fill_null(0)
        .rename({"id_source": "id_node"})
    )

    def ensure_base_cols(df: pl.DataFrame, needed: Iterable[str]) -> pl.DataFrame:
        missing = [c for c in needed if c not in df.columns]
        if missing:
            df = df.with_columns([pl.lit(0).cast(pl.Int64).alias(c) for c in missing])
        return df

    patterns = [
        format(i, f"0{tau - 1}b") for i in range(1, 2 ** (tau - 1))
    ]  # '001', '010', ...
    # link_type indices used in mapping (DuckDB used 1 and 2*i / 2*i+1 for i>=1)
    even_idxs = {i: 2 * i for i in range(1, 2 ** (tau - 1))}  # 2,4,...,2**tau-2
    odd_idxs = {
        0: 1,
        **{i: 2 * i + 1 for i in range(1, 2 ** (tau - 1))},
    }  # 1,3,5,...,2**tau-1

    # Build IN features
    needed_in = []
    for attr in attributes:
        needed_in.extend([f"{attr}_{even_idxs[i]}" for i in range(1, 2 ** (tau - 1))])
        needed_in.extend([f"{attr}_{odd_idxs[i]}" for i in range(0, 2 ** (tau - 1))])
    pivot_in = ensure_base_cols(pivot_in, needed_in)

    in_feature_exprs = []
    for i, patt in zip(range(1, 2 ** (tau - 1)), patterns):
        for attr in attributes:
            # context i_attr_pattern = attr_(2*i) + attr_(2*i+1), i>=1
            in_feature_exprs.append(
                (
                    pl.col(f"{attr}_{even_idxs[i]}") + pl.col(f"{attr}_{odd_idxs[i]}")
                ).alias(f"i_{attr}_{patt}")
            )
        # transition i_attr_0..01 from attr_1; and i_attr_pattern1 from attr_(2*i+1), i>=1
    for attr in attributes:
        in_feature_exprs.append(
            pl.col(f"{attr}_{odd_idxs[0]}").alias(
                f"i_{attr}_{format(0, f'0{tau - 1}b')}1"
            )
        )
    for i, patt in zip(range(1, 2 ** (tau - 1)), patterns):
        for attr in attributes:
            in_feature_exprs.append(
                pl.col(f"{attr}_{odd_idxs[i]}").alias(f"i_{attr}_{patt}1")
            )

    pivot_in_mapped = pivot_in.select(["id_node", "date", *in_feature_exprs])

    # Build OUT features
    needed_out = []
    for attr in attributes:
        needed_out.extend([f"{attr}_{even_idxs[i]}" for i in range(1, 2 ** (tau - 1))])
        needed_out.extend([f"{attr}_{odd_idxs[i]}" for i in range(0, 2 ** (tau - 1))])
    pivot_out = ensure_base_cols(pivot_out, needed_out)

    out_feature_exprs = []
    for i, patt in zip(range(1, 2 ** (tau - 1)), patterns):
        for attr in attributes:
            out_feature_exprs.append(
                (
                    pl.col(f"{attr}_{even_idxs[i]}") + pl.col(f"{attr}_{odd_idxs[i]}")
                ).alias(f"o_{attr}_{patt}")
            )
    for attr in attributes:
        out_feature_exprs.append(
            pl.col(f"{attr}_{odd_idxs[0]}").alias(
                f"o_{attr}_{format(0, f'0{tau - 1}b')}1"
            )
        )
    for i, patt in zip(range(1, 2 ** (tau - 1)), patterns):
        for attr in attributes:
            out_feature_exprs.append(
                pl.col(f"{attr}_{odd_idxs[i]}").alias(f"o_{attr}_{patt}1")
            )

    pivot_out_mapped = pivot_out.select(["id_node", "date", *out_feature_exprs])

    # --- Merge IN/OUT, attach node_attr (numeric), and persist ---
    keys = pl.concat(
        [
            pivot_in_mapped.select("id_node", "date"),
            pivot_out_mapped.select("id_node", "date"),
        ]
    ).unique()

    links_pivot = (
        keys.join(pivot_in_mapped, on=["id_node", "date"], how="left")
        .join(pivot_out_mapped, on=["id_node", "date"], how="left")
        .fill_null(0)
    )

    # attach node_attr as numeric class id in order of `attributes`
    attr_to_id = {a: i for i, a in enumerate(attributes)}
    node_attr_df = firms_with_attr.with_columns(
        pl.col("attr").replace(attr_to_id).cast(pl.Int32).alias("node_attr")
    ).select("id_node", "node_attr")

    links_df = (
        links_df.select(pl.col("*").exclude("target_attr", "source_attr"))
        .join(node_attr_df, left_on="id_target", right_on="id_node", how="left")
        .rename({"node_attr": "target_attr"})
        .join(node_attr_df, left_on="id_source", right_on="id_node", how="left")
        .rename({"node_attr": "source_attr"})
    )

    links_pivot = (
        links_pivot.join(
            node_attr_df, left_on="id_node", right_on="id_node", how="left"
        )
        .with_columns(pl.col("node_attr"))
        .select(
            "id_node",
            "date",
            "node_attr",
            *[
                c
                for c in links_pivot.columns
                if c not in ("id_node", "date", "node_attr")
            ],
        )
    )

    # Cast all feature cols to Int64 (counts) for consistency
    feature_cols = [
        c for c in links_pivot.columns if c not in ("id_node", "date", "node_attr")
    ]
    links_pivot = links_pivot.with_columns(
        [pl.col(c).cast(pl.Int64) for c in feature_cols]
    )

    # Save
    links_path = os.path.join(output_dir, f"links_{tau}_{num_classes}.parquet")
    links_df.write_parquet(links_path)

    links_pivot_path = os.path.join(
        output_dir, f"links_pivot_{tau}_{num_classes}.parquet"
    )
    links_pivot.write_parquet(links_pivot_path)

    logger.info(f"Saved: {links_path}, {links_pivot_path}")
