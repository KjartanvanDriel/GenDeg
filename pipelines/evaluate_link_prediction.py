"""
Link prediction evaluation pipeline for temporal networks.

Evaluates link prediction using:
1. Generalized degree model (gamma-deg)
2. Link frequency baseline (f-Bank)
3. EdgeBank baseline

Usage:
    python pipelines/evaluate_link_prediction.py data=tgbl_flight data.tau=2
    python pipelines/evaluate_link_prediction.py -m data.tau=2,3,4
"""

import logging
import os
import pickle
from pathlib import Path

import hydra
import numpy as np
import polars as pl
import torch
from omegaconf import DictConfig
from tqdm import tqdm

logger = logging.getLogger(__name__)

from generalized_degrees.config.hydra_resolvers import get_device, register_resolvers
from generalized_degrees.config.paths import get_data_paths, get_project_name
from generalized_degrees.gamma_degree.etns_preprocess import prepare_data
from generalized_degrees.gamma_degree.model_manager import load_nf_model
from generalized_degrees.io.etns_data_wrapper import ETNSDataWrapper_parquet

register_resolvers()


def load_test_data(cfg: DictConfig) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """
    Load test data from pickle and edge list.

    Returns:
        test_data_lf: LazyFrame with (src, dst, date) for test edges and negatives
        edge_list_lf: LazyFrame with original edge list
    """
    data_dir = Path(cfg.paths.data_root) / cfg.paths.datasets[cfg.data.name]

    # Load edge list
    edges_path = data_dir / cfg.data.weights_file
    edge_list_lf = pl.scan_parquet(edges_path)

    # Load test data pickle
    test_pickle_path = data_dir / cfg.evaluation.test_data_file
    with open(test_pickle_path, "rb") as f:
        test_data = pickle.load(f)
    date_list = [k[2] for k in list(test_data.keys())]

    # Sample test examples if n_examples is specified
    key_list = list(test_data.keys())
    n_examples = cfg.evaluation.n_examples
    if n_examples is not None and n_examples < len(key_list):
        random_indices = np.random.choice(len(key_list), size=n_examples, replace=False)
        keys = [key_list[i] for i in random_indices]
    else:
        keys = key_list

    # Build test dataframe: each key is (src, dst, date), value is list of negative samples
    test_data_lf = (
        pl.DataFrame(
            {
                "src": [k[0] for k in keys],
                "dst": [[k[1], *test_data[k]] for k in keys],
                "date": [k[2] for k in keys],
            },
            schema={"src": pl.Int64, "dst": pl.List(pl.Float64), "date": pl.Int64},
        )
        .explode("dst")
        .with_columns(pl.col("dst").cast(pl.Int64))
        .with_columns(
            pl.col("date").truediv(86400).cast(pl.Int64).mul(86400)
        )  # Normalize to day
        .lazy()
    )

    return test_data_lf, edge_list_lf


def create_node_id_mapping(edge_list_lf: pl.LazyFrame, cfg: DictConfig) -> pl.LazyFrame:
    """Create mapping from original node IDs to sequential indices."""
    src_col = cfg.data.link_columns.source
    dst_col = cfg.data.link_columns.target

    node_ids = (
        edge_list_lf.select(pl.concat_list([src_col, dst_col]))
        .explode(src_col)
        .rename({src_col: "id"})
        .unique(maintain_order=True)
        .with_columns(pl.int_range(0, pl.len()).alias("index"))
    )

    return node_ids


def remap_test_data(
    test_data_lf: pl.LazyFrame, node_ids: pl.LazyFrame, delta_date: int
) -> pl.LazyFrame:
    """Remap test data node IDs using the node mapping."""
    return (
        test_data_lf.join(node_ids, left_on="src", right_on="index")
        .drop("src")
        .rename({"id": "src"})
        .join(node_ids, left_on="dst", right_on="index")
        .drop("dst")
        .rename({"id": "dst"})
        .with_columns(pl.col("date").truediv(delta_date).cast(pl.Int64))
    )


def compute_link_frequency_baseline(links: pl.LazyFrame, min_date: int) -> pl.LazyFrame:
    """
    Compute link frequency baseline from training data.

    Returns DataFrame with link_type -> ratio mapping.
    """
    filtered_links = links.filter(pl.col("date") < min_date)

    # Count transitions at t-1 (all links of type)
    count_tmin1 = (
        filtered_links.select(pl.col("link_type") // 2)
        .group_by(["link_type"])
        .agg(pl.count())
        .sort("link_type")
    )

    # Count transitions at t (only successful attachments - odd link types)
    count_t = (
        filtered_links.filter(pl.col("link_type") % 2 == 1)
        .select(pl.col("link_type") // 2)
        .group_by(["link_type"])
        .agg(pl.count())
        .sort("link_type")
    )

    # Compute ratio
    link_type_map = (
        count_t.join(count_tmin1, on="link_type", suffix="_tmin1")
        .with_columns((pl.col("count") / pl.col("count_tmin1")).alias("ratio"))
        .with_columns(
            pl.when(pl.col("link_type") == 0)
            .then(1e-5)
            .otherwise(pl.col("ratio"))
            .alias("ratio")
        )
    )

    return link_type_map


def compute_edgebank_baseline(
    edge_list_lf: pl.LazyFrame,
    test_data_lf: pl.LazyFrame,
    cfg: DictConfig,
) -> pl.LazyFrame:
    """
    Compute EdgeBank baseline based on recent edge recurrence.

    Returns LazyFrame with p_edgebank column.
    """
    src_col = cfg.data.link_columns.source
    dst_col = cfg.data.link_columns.target
    ts_col = cfg.data.link_columns.timestamp
    window_days = cfg.evaluation.edgebank_window
    delta_date = cfg.data.delta_date

    edge_bank = (
        pl.concat(
            [
                edge_list_lf.select([src_col, dst_col, ts_col]).rename(
                    {src_col: "src", dst_col: "dst", ts_col: "date"}
                ),
                test_data_lf.select(["src", "dst", "date"]),
            ]
        )
        .unique()
        .sort(["src", "dst", "date"])
        .with_columns(pl.col("date").shift().over(["src", "dst"]).alias("date_prev"))
        .with_columns((pl.col("date") - pl.col("date_prev")).alias("delta_t"))
        .with_columns(pl.col("date").cast(pl.Int64))
        .lazy()
    )

    # Join with test data and compute recency indicator
    result = (
        test_data_lf.join(edge_bank, on=["src", "dst", "date"], how="left")
        .with_columns(
            pl.col("delta_t")
            .lt(delta_date * window_days)
            .cast(pl.Float32)
            .alias("p_edgebank")
        )
        .select("p_edgebank")
        .fill_null(0.0)
    )

    return result


def run_model_inference(
    model: torch.nn.Module,
    features_joined_df: pl.DataFrame,
    cfg: DictConfig,
) -> tuple[pl.LazyFrame, pl.LazyFrame, np.ndarray]:
    """
    Run normalizing flow model inference to compute link probabilities.

    Args:
        model: The trained normalizing flow model
        features_joined_df: COLLECTED DataFrame with (id, date, features...)
        cfg: Hydra config

    Returns:
        in_probabilities: LazyFrame with (id, date, link_type, probability)
        out_probabilities: LazyFrame with (id, date, link_type, probability)
        new_result_p: Default probabilities for new nodes
    """
    tau = cfg.data.tau
    num_classes = cfg.data.num_classes
    n_trials = cfg.evaluation.n_trials
    chunk_size = cfg.evaluation.chunk_size
    N_network = cfg.evaluation.N_network
    entry_probability = cfg.evaluation.entry_probability

    # Prepare tensor data (already collected)
    device = next(model.parameters()).device
    n_alpha_beta = torch.tensor(
        features_joined_df.drop(["date", "id"]).to_numpy().astype(float),
        dtype=torch.float32,
        device=device,
    )

    X, context = prepare_data(n_alpha_beta, tau, num_classes)
    X = X.to(device)
    context = context.to(device)

    # Get previous degree context
    X_in_prev = context[:, num_classes : num_classes * (2 ** (tau - 1))] * 8
    X_out_prev = context[:, num_classes * (2 ** (tau - 1)) :] * 8

    # Mask for new nodes (no history)
    mask = (X_in_prev.sum(dim=1) + X_out_prev.sum(dim=1)) == 0

    # Initialize result tensor
    result_p = torch.zeros(X.shape, device=device)

    # Process in chunks
    chunks = [
        (i, min(i + chunk_size, X.shape[0])) for i in range(0, X.shape[0], chunk_size)
    ]

    with torch.no_grad():
        for chunk_start, chunk_end in tqdm(chunks, desc="Model inference"):
            result_slices = _get_result_slices(
                result_p, chunk_start, chunk_end, tau, num_classes
            )

            for _ in range(n_trials):
                alpha_beta = model.sample(
                    chunk_end - chunk_start, context[chunk_start:chunk_end]
                )
                _accumulate_probabilities(
                    result_slices,
                    alpha_beta,
                    X_in_prev[chunk_start:chunk_end],
                    X_out_prev[chunk_start:chunk_end],
                    n_trials,
                    N_network,
                    num_classes,
                    tau,
                )

    # Handle new nodes with averaged probabilities
    new_result_p = result_p[mask].mean(dim=0)
    result_p[mask] *= 0
    result_p[mask] += new_result_p * entry_probability
    new_result_p = new_result_p.detach().cpu().numpy()

    # Split into in/out probabilities
    in_probs = result_p[:, : num_classes * 2 ** (tau - 1)].detach().cpu().numpy()
    out_probs = result_p[:, num_classes * 2 ** (tau - 1) :].detach().cpu().numpy()

    # Extract id/date columns (already collected, no re-evaluation needed)
    id_date_df = features_joined_df.select(["id", "date"])

    # Convert to LazyFrames
    in_probabilities = _create_probability_lazyframe(
        in_probs, id_date_df, num_classes, tau
    )
    out_probabilities = _create_probability_lazyframe(
        out_probs, id_date_df, num_classes, tau
    )

    return in_probabilities, out_probabilities, new_result_p


def _get_result_slices(result_p, start, end, tau, num_classes):
    """Get slices of result tensor for accumulation."""
    return {
        "in_beta": result_p[start:end, :num_classes],
        "in_alpha": result_p[start:end, num_classes : num_classes * 2 ** (tau - 1)],
        "out_beta": result_p[
            start:end, num_classes * 2 ** (tau - 1) : num_classes * (2 ** (tau - 1) + 1)
        ],
        "out_alpha": result_p[start:end, num_classes * (2 ** (tau - 1) + 1) :],
    }


def _accumulate_probabilities(
    slices, alpha_beta, X_in_prev, X_out_prev, n_trials, N_network, num_classes, tau
):
    """Accumulate probability estimates from a single sample."""
    eps = 1e-6

    beta_in = alpha_beta[:, :num_classes]
    alpha_in = alpha_beta[:, num_classes : num_classes * 2 ** (tau - 1)]
    beta_out = alpha_beta[
        :, num_classes * 2 ** (tau - 1) : num_classes * (2 ** (tau - 1) + 1)
    ]
    alpha_out = alpha_beta[:, num_classes * (2 ** (tau - 1) + 1) :]

    slices["in_beta"][:] += (beta_in.exp() - 1).floor() / n_trials / N_network
    slices["in_alpha"][:] += (
        (torch.exp(X_in_prev) * alpha_in).floor() / (torch.exp(X_in_prev) - 1 + eps)
    ) / n_trials
    slices["out_beta"][:] += (beta_out.exp() - 1).floor() / n_trials / N_network
    slices["out_alpha"][:] += (
        (torch.exp(X_out_prev) * alpha_out).floor() / (torch.exp(X_out_prev) - 1 + eps)
    ) / n_trials


def _create_probability_lazyframe(
    probs: np.ndarray, id_date_df: pl.DataFrame, num_classes: int, tau: int
) -> pl.LazyFrame:
    """Create a LazyFrame from probability array.

    Args:
        probs: Probability array
        id_date_df: COLLECTED DataFrame with just ["id", "date"] columns
        num_classes: Number of classes
        tau: Tau parameter
    """
    n_link_types = num_classes * 2 ** (tau - 1)
    prob_df = pl.DataFrame(
        probs, schema={f"{i}": pl.Float64 for i in range(n_link_types)}
    )

    # Add id and date columns (already collected)
    prob_df = pl.concat([id_date_df, prob_df], how="horizontal")

    # Unpivot to long format
    prob_df = (
        prob_df.melt(
            id_vars=["id", "date"],
            value_vars=[f"{i}" for i in range(n_link_types)],
            variable_name="link_type",
            value_name="probability",
        )
        .with_columns(pl.col("link_type").cast(pl.Int64))
        .lazy()
    )

    return prob_df


def compute_mrr(probabilities: torch.Tensor) -> float:
    """
    Compute Mean Reciprocal Rank.

    Args:
        probabilities: Tensor of shape (n_samples, 21) where first column is positive
    """
    p_pos = probabilities[:, :1]
    p_neg = probabilities[:, 1:]

    optimistic_rank = (p_neg > p_pos).sum(dim=1) + 1
    pessimistic_rank = (p_neg >= p_pos).sum(dim=1) + 1
    ranking = 0.5 * optimistic_rank + 0.5 * pessimistic_rank

    mrr = (1 / ranking).mean().item()
    return mrr


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    torch.manual_seed(cfg.evaluation.seed)
    np.random.seed(cfg.evaluation.seed)

    # Set up device
    device = get_device(cfg.device)
    logger.info(f"Using device: {device}")

    tau = cfg.data.tau
    num_classes = cfg.data.num_classes
    dataset = cfg.data.name

    logger.info(f"Evaluating link prediction for {dataset} with tau={tau}")

    # 1. Load test data and edge list
    test_data_lf, edge_list_lf = load_test_data(cfg)
    node_ids = create_node_id_mapping(edge_list_lf, cfg)
    test_data_lf = remap_test_data(test_data_lf, node_ids, cfg.data.delta_date)

    # Get min date for filtering training data
    min_date = test_data_lf.select(pl.col("date").min()).collect()[0, 0]
    logger.info(f"Minimum test date: {min_date}")

    # 2. Load ETN data and model
    wrapper = ETNSDataWrapper_parquet(*get_data_paths(cfg))
    features, links = wrapper.get_training_data_ETNs(
        return_links=True,
        tensorized=False,
        return_node_id=True,
        return_node_date=True,
        return_links_date=True,
    )

    project_name = get_project_name(cfg)
    model, dequantizer, modelId, saved_cfg = load_nf_model(
        cfg, project_name, device=device
    )
    model.eval()  # Set model to evaluation mode
    logger.info(f"Loaded model: {project_name}_modelId={modelId}")

    # 3. Compute baselines
    link_freq_map = compute_link_frequency_baseline(links, min_date)
    link_edgebank_map = link_freq_map.select("link_type").with_columns(
        pl.when(pl.col("link_type") == 0).then(0.0).otherwise(1.0).alias("p_edgebank")
    )

    # 4. Join test data with link types
    test_links = (
        test_data_lf.join(
            links,
            how="left",
            left_on=["src", "dst", "date"],
            right_on=["id_source", "id_target", "date"],
        )
        .with_columns(pl.col("link_type").fill_null(1))
        .drop("target_attr", "source_attr")
        .with_columns(pl.col("link_type") // 2)
    )

    # 5. Get unique id-date pairs for inference
    id_date_pairs = pl.concat(
        [
            test_data_lf.select(["src", "date"]).rename({"src": "id"}),
            test_data_lf.select(["dst", "date"]).rename({"dst": "id"}),
        ],
        how="vertical",
    ).unique()

    features_joined = id_date_pairs.lazy().join(
        features, left_on=["id", "date"], right_on=["id_node", "date"]
    )

    # 6. Run model inference
    # IMPORTANT: Collect features_joined ONCE to avoid re-evaluation
    logger.info("Collecting features for inference...")
    features_joined_df = features_joined.collect()
    logger.info(f"Collected {len(features_joined_df)} feature rows")

    # print(features_joined_df)

    in_probs, out_probs, new_result_p = run_model_inference(
        model, features_joined_df, cfg
    )

    # 7. Compute test link probabilities
    test_link_probs = (
        test_links.join(
            in_probs,
            left_on=["dst", "date", "link_type"],
            right_on=["id", "date", "link_type"],
            how="left",
        )
        .rename({"probability": "in_s"})
        .join(
            out_probs,
            left_on=["src", "date", "link_type"],
            right_on=["id", "date", "link_type"],
            how="left",
        )
        .rename({"probability": "out_s"})
        .with_columns(
            [
                pl.col("in_s").fill_null(new_result_p[0]),
                pl.col("out_s").fill_null(new_result_p[num_classes * 2 ** (tau - 1)]),
            ]
        )
    )

    # 8. Evaluate MRR for each method
    # IMPORTANT: Collect test_link_probs ONCE to avoid re-evaluating the entire join chain
    logger.info("Collecting test link probabilities...")
    test_link_probs_df = test_link_probs.collect()
    logger.info(f"Collected {len(test_link_probs_df)} rows")

    results = {}

    # Model (sum of in + out probabilities)
    model_scores = test_link_probs_df.select(
        pl.col("in_s").add(pl.col("out_s")).alias("sum")
    )
    p_model = torch.tensor(model_scores.to_numpy()).reshape(-1, 21)
    results["model"] = compute_mrr(p_model)

    # Link frequency baseline - join with collected DataFrame
    link_freq_scores = test_link_probs_df.join(
        link_freq_map.collect(), on="link_type", how="left"
    ).select("ratio")
    p_freq = torch.tensor(link_freq_scores.to_numpy()).reshape(-1, 21)
    results["link_frequency"] = compute_mrr(p_freq)

    # EdgeBank baseline (using link type mapping)
    edgebank_type_scores = test_link_probs_df.join(
        link_edgebank_map.collect(), on="link_type", how="left"
    ).select("p_edgebank")
    p_edgebank = torch.tensor(edgebank_type_scores.to_numpy()).reshape(-1, 21)
    results["edgebank"] = compute_mrr(p_edgebank)

    logger.info(f"Results for tau={tau}:")
    for method, mrr in results.items():
        logger.info(f"  {method}: MRR = {mrr:.4f}")

    # 9. Save results
    output_dir = Path(cfg.evaluation.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{project_name}_tau={tau}_mrr.pkl"
    with open(output_file, "wb") as f:
        pickle.dump(
            {
                "tau": tau,
                "dataset": dataset,
                "modelId": modelId,
                "results": results,
            },
            f,
        )
    logger.info(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()
