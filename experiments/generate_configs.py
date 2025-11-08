#!/usr/bin/env python3
"""
Helper script to generate individual JSON config files.
Usage: python generate_configs.py
"""

import json
import os

# All configurations
configs = {
    "config_1_loss_lambda_residual_sweep.json": {
        "description": "Sweep over loss_type, lambda_rbm, and residual (9 × 11 × 11 = 1089 experiments)",
        "dataset": "Cora",
        "split": "public",
        "model": "RBMNet",
        "runs": 1,
        "epochs": 200,
        "optimizer": "Adam",
        "lr": 0.01,
        "k": 5,
        "num_layers": 2,
        "forward_sampling": "gumbel_softmax",
        "backward_sampling": "sigmoid",
        "logger": "loss_lambda_residual_sweep",
        "loss_type": [
            "cross_entropy",
            "graph_smoothing",
            "cd",
            "reconstruction",
            "normalized_reconstruction",
            "contrastive_divergence",
            "free_energy",
            "kl_divergence",
            "huber"
        ],
        "lambda_rbm": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "residual": [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    },

    "config_2_sampling_methods.json": {
        "description": "Sweep over sampling methods (9 × 9 = 81 experiments)",
        "dataset": "Cora",
        "split": "public",
        "model": "RBMNet",
        "runs": 10,
        "epochs": 200,
        "optimizer": "Adam",
        "lr": 0.01,
        "k": 5,
        "num_layers": 2,
        "loss_type": "cd",
        "lambda_rbm": 0.1,
        "residual": 0.5,
        "logger": "sampling_methods_sweep",
        "forward_sampling": [
            "bernoulli",
            "sigmoid",
            "gumbel_softmax",
            "concrete",
            "straight_through",
            "gaussian",
            "uniform_threshold",
            "relaxed_bernoulli",
            "spike_and_slab"
        ],
        "backward_sampling": [
            "bernoulli",
            "sigmoid",
            "gumbel_softmax",
            "concrete",
            "straight_through",
            "gaussian",
            "uniform_threshold",
            "relaxed_bernoulli",
            "spike_and_slab"
        ]
    },

    "config_3_learning_rates.json": {
        "description": "Sweep over learning rates (5 experiments)",
        "dataset": "Cora",
        "split": "public",
        "model": "RBMNet",
        "runs": 10,
        "epochs": 200,
        "optimizer": "Adam",
        "k": 5,
        "num_layers": 2,
        "forward_sampling": "gumbel_softmax",
        "backward_sampling": "sigmoid",
        "loss_type": "cd",
        "lambda_rbm": 0.1,
        "residual": 0.5,
        "logger": "learning_rate_sweep",
        "lr": [0.01, 0.005, 0.001, 0.0005, 0.0001]
    },

    "config_4_datasets_and_splits.json": {
        "description": "Sweep over datasets and splits (3 × 4 = 12 experiments)",
        "model": "RBMNet",
        "runs": 10,
        "epochs": 200,
        "optimizer": "Adam",
        "lr": 0.01,
        "k": 5,
        "num_layers": 2,
        "forward_sampling": "gumbel_softmax",
        "backward_sampling": "sigmoid",
        "loss_type": "cd",
        "lambda_rbm": 0.1,
        "residual": 0.5,
        "logger": "dataset_split_sweep",
        "dataset": ["Cora", "CiteSeer", "PubMed"],
        "split": ["fixed", "public", "full", "complete"]
    },

    "config_5_custom_splits.json": {
        "description": "Sweep over custom splits (6 experiments)",
        "dataset": "Cora",
        "model": "RBMNet",
        "runs": 10,
        "epochs": 200,
        "optimizer": "Adam",
        "lr": 0.01,
        "k": 5,
        "num_layers": 2,
        "forward_sampling": "gumbel_softmax",
        "backward_sampling": "sigmoid",
        "loss_type": "cd",
        "lambda_rbm": 0.1,
        "residual": 0.5,
        "logger": "custom_split_sweep",
        "split": [
            "fixed",
            "full",
            "custom-70-15-15",
            "custom-60-20-20",
            "custom-50-25-25",
            "custom-80-10-10"
        ]
    },

    "config_6_k_steps.json": {
        "description": "Sweep over k steps (10 experiments)",
        "dataset": "Cora",
        "split": "public",
        "model": "RBMNet",
        "runs": 10,
        "epochs": 200,
        "optimizer": "Adam",
        "lr": 0.01,
        "num_layers": 2,
        "forward_sampling": "gumbel_softmax",
        "backward_sampling": "sigmoid",
        "loss_type": "cd",
        "lambda_rbm": 0.1,
        "residual": 0.5,
        "logger": "k_steps_sweep",
        "k": [1, 2, 3, 4, 5, 7, 10, 15, 20, 25]
    },

    "config_7_num_layers.json": {
        "description": "Sweep over number of layers (7 experiments)",
        "dataset": "Cora",
        "split": "public",
        "model": "RBMNet",
        "runs": 10,
        "epochs": 200,
        "optimizer": "Adam",
        "lr": 0.01,
        "k": 5,
        "forward_sampling": "gumbel_softmax",
        "backward_sampling": "sigmoid",
        "loss_type": "cd",
        "lambda_rbm": 0.1,
        "residual": 0.5,
        "logger": "num_layers_sweep",
        "num_layers": [1, 2, 3, 4, 5, 6, 7]
    },

    "config_8_alpha_sweep.json": {
        "description": "Sweep over alpha values (11 experiments)",
        "dataset": "Cora",
        "split": "public",
        "model": "RBMNet",
        "runs": 10,
        "epochs": 200,
        "optimizer": "Adam",
        "lr": 0.01,
        "k": 5,
        "num_layers": 2,
        "forward_sampling": "gumbel_softmax",
        "backward_sampling": "sigmoid",
        "loss_type": "cd",
        "lambda_rbm": 0.1,
        "residual": 0.5,
        "logger": "alpha_sweep",
        "alpha": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    },

    "config_9_residual_alpha.json": {
        "description": "Sweep over residual and alpha (11 × 11 = 121 experiments)",
        "dataset": "Cora",
        "split": "public",
        "model": "RBMNet",
        "runs": 10,
        "epochs": 200,
        "optimizer": "Adam",
        "lr": 0.01,
        "k": 5,
        "num_layers": 2,
        "forward_sampling": "gumbel_softmax",
        "backward_sampling": "sigmoid",
        "loss_type": "cd",
        "lambda_rbm": 0.1,
        "logger": "residual_alpha_sweep",
        "residual": [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "alpha": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    },

    "config_10_comprehensive_small.json": {
        "description": "Small comprehensive sweep for quick testing (2 × 2 × 2 × 2 = 16 experiments)",
        "dataset": "Cora",
        "split": "public",
        "model": "RBMNet",
        "runs": 5,
        "epochs": 100,
        "optimizer": "Adam",
        "forward_sampling": "gumbel_softmax",
        "backward_sampling": "sigmoid",
        "logger": "comprehensive_small",
        "lr": [0.01, 0.001],
        "k": [1, 5],
        "num_layers": [2, 3],
        "loss_type": ["cd", "free_energy"],
        "lambda_rbm": 0.1,
        "residual": 0.5
    },

    "config_11_best_practices.json": {
        "description": "Recommended sweep for finding optimal hyperparameters (3 × 3 × 3 = 27 experiments)",
        "dataset": "Cora",
        "split": "public",
        "model": "RBMNet",
        "runs": 10,
        "epochs": 200,
        "optimizer": "Adam",
        "forward_sampling": "gumbel_softmax",
        "backward_sampling": "sigmoid",
        "logger": "best_practices",
        "lr": [0.001, 0.005, 0.01],
        "k": [3, 5, 7],
        "residual": [0.3, 0.5, 0.7],
        "num_layers": 2,
        "loss_type": "cd",
        "lambda_rbm": 0.1
    }
}


def main():
    """Generate individual JSON config files."""
    output_dir = "configs"
    os.makedirs(output_dir, exist_ok=True)

    print(f"Generating {len(configs)} configuration files...")
    print("=" * 60)

    for filename, config in configs.items():
        filepath = os.path.join(output_dir, filename)

        # Extract description and remove it from the config
        description = config.pop('description', '')

        # Write JSON file
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2)

        print(f"✓ {filename}")
        if description:
            print(f"  {description}")
        print()

    print("=" * 60)
    print(f"All config files generated in '{output_dir}/' directory")
    print("\nUsage examples:")
    print(f"  python experiment_runner.py --config {output_dir}/config_3_learning_rates.json")
    print(f"  python experiment_runner.py --config {output_dir}/config_10_comprehensive_small.json")


if __name__ == "__main__":
    main()