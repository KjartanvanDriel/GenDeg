#!/bin/bash
# Full pipeline for temporal network synthesis and evaluation.
# Usage: ./run_pipeline.sh

set -e  # Exit on first error

echo "=========================================="
echo "Step 1/6: ETN Extraction"
echo "=========================================="
python pipelines/extract_etns.py -m +experiment=main_sweep

echo "=========================================="
echo "Step 2/6: Model Training"
echo "=========================================="
python pipelines/train_generalized_degrees.py -m +experiment=main_sweep

echo "=========================================="
echo "Step 3/6: Network Construction"
echo "=========================================="
python pipelines/construct_network.py -m +experiment=main_sweep

echo "=========================================="
echo "Step 4/6: Post-processing (Main Figure)"
echo "=========================================="
python pipelines/postprocess_main_figure/evaluate_jaccard_clean.py -m +experiment=main_sweep

python pipelines/postprocess_main_figure/compute_death_rates.py -m data=tgbl_flight data.tau=3
python pipelines/postprocess_main_figure/compute_degree_distributions.py -m data=tgbl_flight data.tau=3

echo "=========================================="
echo "Step 5/6: Link Prediction (tgbl-flight)"
echo "=========================================="
python pipelines/evaluate_link_prediction.py -m +experiment=tgbl_link

echo "=========================================="
echo "Step 6/6: Generate Plots"
echo "=========================================="
python reports/plot_main_figure.py
python reports/plot_link_prediction.py data=tgbl_flight

echo "=========================================="
echo "Pipeline complete!"
echo "=========================================="
