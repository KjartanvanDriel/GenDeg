# Generalized Degrees for Scalable Discrete Time Dynamic Graph Generation

Code for the extended abstract [*Generalized Degrees for Scalable Discrete Time Dynamic Graph Generation*](https://openreview.net/forum?id=yVJXsCC8NY) (LOG 2025, Oral).

## Installation

### Prerequisites
- Python 3.11+
- Conda (recommended)

### Setup

```bash
# Create environment
conda create -n env python=3.11 -y
conda activate env

# Install package
pip install -e .
```

## Quick Start

Run the full pipeline with a single command:

```bash
./run_pipeline.sh
```

This executes all steps: ETN extraction, model training, network generation, evaluation, and plotting.

## Full Pipeline

### 1. ETN Extraction
Converts raw parquet edge data into Egocentric Temporal Networks with generalized degree features.

```bash
python pipelines/extract_etns.py                           # Default (tgbl_flight)
python pipelines/extract_etns.py data=tgbl_flight          # TGBL-Flight dataset
python pipelines/extract_etns.py data.tau=3                # Custom memory depth
```

### 2. Model Training
Trains RealNVP normalizing flow + dequantizer on ETN data.

```bash
python pipelines/train_generalized_degrees.py data=tgbl_flight
python pipelines/train_generalized_degrees.py train.learning_rate=0.0005  # Custom LR
```

### 3. Network Generation
Uses trained model to generate new networks timestep-by-timestep.

```bash
python pipelines/construct_network.py data=tgbl_flight
python pipelines/construct_network.py network.num_runs=5   # Multiple runs
```

### 4. Link Prediction Evaluation (TGBL-Flight)
```bash
python pipelines/evaluate_link_prediction.py data=tgbl_flight
```

### 5. Post-processing & Plots
```bash
python pipelines/postprocess_main_figure/run_all.py
python reports/plot_main_figure.py
python reports/plot_link_prediction.py data=tgbl_flight
```

## Parameter Sweeps

Use Hydra's multirun mode (`-m`) for parameter sweeps:

```bash
# Multi-tau
python pipelines/extract_etns.py -m data.tau=2,3,4

# Combined sweep
python pipelines/train_generalized_degrees.py -m data.tau=2,3
```

## Configuration

Configuration uses [Hydra](https://hydra.cc/). Override any parameter via CLI:

```bash
python pipelines/train_generalized_degrees.py \
    data=tgbl_flight \
    data.tau=3 \
    train.learning_rate=0.001 \
    train.num_epochs=50
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.tau` | Memory depth (past timesteps) | 2 |
| `data.num_classes` | Node type classes | 1 |
| `train.learning_rate` | Learning rate | 1e-3 |
| `train.batch_size` | Batch size | 300 |
| `train.num_epochs` | Training epochs | 20 |
| `network.num_transitions` | Generation timesteps | 4 |
| `network.num_runs` | Independent runs | 1 |

## Datasets

### Supported
- **TGBL-Flight** (`data=tgbl_flight`): Daily flight network

### Adding New Datasets
1. Place parquet files in `data/<dataset_name>/`
2. Create config at `conf/data/<dataset_name>.yaml`
3. Define: file paths, column mappings, date range, tau, classes

## Key Concepts

- **ETN**: Egocentric Temporal Network - node-centric view of temporal patterns
- **tau**: Memory depth - how many past timesteps influence predictions
- **Generalized degrees**: Features capturing connectivity patterns per edge type partition
- **Dequantizer**: Handles discrete-to-continuous conversion for integer degrees

## Experiment Tracking

Uses [Weights & Biases](https://wandb.ai/) for logging. Configure in `conf/logging/wandb.yaml`:

```yaml
wandb:
  enabled: true
  project_prefix: gamma_degree
  entity: your-username  # Optional
```

Disable with `logging=local`.

## Outputs

- **Models**: `output/gamma_degrees/models/`
- **Synthetic Networks**: `output/synthetic_net/`
- **Figures**: `output/main_figure/paper_figures/`
- **Link Prediction**: `output/link_prediction/`

## Citation

```bibtex
@inproceedings{vandriel2025generalized,
    title={Generalized Degrees for Scalable Discrete Time Dynamic Graph Generation},
    author={Kjartan van Driel and Leonardo Niccol{\`o} Ialongo and Pablo Andr{\'e}s Astudillo and Stefan Thurner},
    booktitle={The Third Learning on Graphs Conference},
    year={2025},
    url={https://openreview.net/forum?id=yVJXsCC8NY}
}
```