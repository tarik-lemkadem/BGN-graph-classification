# Boltzmann Graph Network (BGN)

## Overview
The Boltzmann Graph Network (BGN) is a novel graph neural network framework that integrates deterministic GNN aggregation with probabilistic transformations inspired by Restricted Boltzmann Machines (RBMs). BGN excels in node classification tasks, particularly under challenging random and geom splits, achieving state-of-the-art performance on datasets such as Cora and CiteSeer, and competitive results on PubMed. By leveraging energy-based learning, BGN assigns low energy to configurations aligned with observed data and higher energy to improbable ones, effectively capturing local and global graph structures as well as higher-order feature dependencies.

This repository contains the implementation of BGN, including scripts to reproduce the benchmark results reported in our study. The benchmarks evaluate BGN against representative GNN baselines across Cora, CiteSeer, and PubMed datasets under public, random, and geom splits.

## Prerequisites
To run the benchmark experiments, ensure the following dependencies are installed:
- **Python**: Version 3.8 or higher
- **PyTorch**: Version 1.12 or higher
- **PyTorch Geometric**: Version 2.0 or higher
- **NumPy**: Version 1.23 or higher
- **SciPy**: Version 1.9 or higher
- **scikit-learn**: Version 1.1 or higher
- **Matplotlib**: Version 3.5 or higher (for visualizations)
- **CUDA** (optional): For GPU acceleration, ensure CUDA-compatible hardware and appropriate PyTorch installation.

Install dependencies using:
```bash
pip install -r requirements.txt
```

## Dataset
The benchmark uses the following citation datasets:
- **Cora**: A citation network with 2,708 nodes and 5,429 edges.
- **CiteSeer**: A citation network with 3,327 nodes and 4,732 edges.
- **PubMed**: A citation network with 19,717 nodes and 44,338 edges.

Datasets are automatically downloaded and processed via PyTorch Geometric when running the benchmark script.

## Running the Benchmark
To reproduce the benchmark results, navigate to the `experiments` directory and execute the provided `benchmark.sh` script. This script runs BGN and baseline models (e.g., GCN, GAT, Geom-GCN) across the Cora, CiteSeer, and PubMed datasets under public, random, and geom splits.

### Command
```bash
cd experiments
bash benchmark.sh
```

### Details
- The script trains and evaluates BGN and baselines, reporting node classification accuracy as shown in Table 1 of the paper.
- Results are saved in the `experiments/` directory as `run_results.md` (summary in Markdown format) and CSV files (detailed metrics).
- Visualizations (e.g., performance plots) are saved in the `vis/` directory.
- Expected runtime: Approximately 2–4 hours on a standard CPU, or 30–60 minutes with a CUDA-enabled GPU, depending on hardware.

### Output
The benchmark generates:
- `experiments/run_results.md`: A summary of performance metrics for all datasets and splits in Markdown format.
- `experiments/cora_results.csv`: Performance metrics for Cora.
- `experiments/citeseer_results.csv`: Performance metrics for CiteSeer.
- `experiments/pubmed_results.csv`: Performance metrics for PubMed.
- `vis/`: Directory containing visualizations (e.g., bar plots or line graphs) comparing model performance across datasets and splits.

Each CSV file includes columns for model name, split type (public, random, geom), mean accuracy, and standard deviation.

## Results
The benchmark replicates the results reported in the paper:
- **Cora**: BGN achieves 88.0% ± 2.0 (random) and 85.8% ± 1.1 (geom), outperforming baselines like Boosting-GAT and Geom-GCN.
- **CiteSeer**: BGN achieves 75.6% ± 1.3 (random) and 75.5% ± 0.8 (geom), surpassing AGNN-w/o share and LDS.
- **PubMed**: BGN achieves 85.6% ± 0.6 (random) and 86.4% ± 0.3 (geom), competitive with Geom-GCN.

For detailed comparisons, refer to `experiments/run_results.md`, the CSV files, or Table 1 in the paper. Visualizations in the `vis/` directory provide graphical comparisons of model performance.

## Visualizations
Below are bar charts visualizing the node classification accuracy of BGN and selected baselines (GCN, GAT, DGCN, Geom-GCN, Boosting-GAT, AGNN-w/o share) across the Cora, CiteSeer, and PubMed datasets for public, random, and geom splits. Error bars represent standard deviations. These charts are representative of the visualizations generated in the `vis/` directory when running the benchmark script.

### Cora Dataset
```chartjs
{
  "type": "bar",
  "data": {
    "labels": ["Public", "Random", "Geom"],
    "datasets": [
      {
        "label": "BGN",
        "data": [81.3, 88.0, 85.8],
        "backgroundColor": "rgba(54, 162, 235, 0.8)",
        "borderColor": "rgba(54, 162, 235, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0.9, "minus": 0.9 },
          "Random": { "plus": 2.0, "minus": 2.0 },
          "Geom": { "plus": 1.1, "minus": 1.1 }
        }
      },
      {
        "label": "GCN",
        "data": [81.5, 79.7, 84.0],
        "backgroundColor": "rgba(255, 99, 132, 0.8)",
        "borderColor": "rgba(255, 99, 132, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0, "minus": 0 },
          "Random": { "plus": 1.2, "minus": 1.2 },
          "Geom": { "plus": 0.5, "minus": 0.5 }
        }
      },
      {
        "label": "GAT",
        "data": [83.0, 79.0, 0],
        "backgroundColor": "rgba(75, 192, 192, 0.8)",
        "borderColor": "rgba(75, 192, 192, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0.7, "minus": 0.7 },
          "Random": { "plus": 1.0, "minus": 1.0 },
          "Geom": { "plus": 0, "minus": 0 }
        }
      },
      {
        "label": "DGCN",
        "data": [83.5, 0, 0],
        "backgroundColor": "rgba(255, 159, 64, 0.8)",
        "borderColor": "rgba(255, 159, 64, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0.1, "minus": 0.1 },
          "Random": { "plus": 0, "minus": 0 },
          "Geom": { "plus": 0, "minus": 0 }
        }
      },
      {
        "label": "Geom-GCN",
        "data": [0, 0, 85.77],
        "backgroundColor": "rgba(153, 102, 255, 0.8)",
        "borderColor": "rgba(153, 102, 255, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0, "minus": 0 },
          "Random": { "plus": 0, "minus": 0 },
          "Geom": { "plus": 0.5, "minus": 0.5 }
        }
      },
      {
        "label": "Boosting-GAT",
        "data": [0, 82.0, 0],
        "backgroundColor": "rgba(255, 206, 86, 0.8)",
        "borderColor": "rgba(255, 206, 86, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0, "minus": 0 },
          "Random": { "plus": 1.0, "minus": 1.0 },
          "Geom": { "plus": 0, "minus": 0 }
        }
      }
    ]
  },
  "options": {
    "plugins": {
      "title": {
        "display": true,
        "text": "Node Classification Accuracy on Cora Dataset",
        "font": { "size": 16 }
      },
      "legend": { "position": "top" }
    },
    "scales": {
      "y": {
        "beginAtZero": false,
        "title": { "display": true, "text": "Accuracy (%)" },
        "min": 70,
        "max": 100
      },
      "x": {
        "title": { "display": true, "text": "Split Type" }
      }
    }
  }
}
```

### CiteSeer Dataset
```chartjs
{
  "type": "bar",
  "data": {
    "labels": ["Public", "Random", "Geom"],
    "datasets": [
      {
        "label": "BGN",
        "data": [64.8, 75.6, 75.5],
        "backgroundColor": "rgba(54, 162, 235, 0.8)",
        "borderColor": "rgba(54, 162, 235, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 1.7, "minus": 1.7 },
          "Random": { "plus": 1.3, "minus": 1.3 },
          "Geom": { "plus": 0.8, "minus": 0.8 }
        }
      },
      {
        "label": "GCN",
        "data": [70.3, 70.8, 72.5],
        "backgroundColor": "rgba(255, 99, 132, 0.8)",
        "borderColor": "rgba(255, 99, 132, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0, "minus": 0 },
          "Random": { "plus": 0.9, "minus": 0.9 },
          "Geom": { "plus": 0.5, "minus": 0.5 }
        }
      },
      {
        "label": "GAT",
        "data": [72.5, 68.0, 0],
        "backgroundColor": "rgba(75, 192, 192, 0.8)",
        "borderColor": "rgba(75, 192, 192, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0.7, "minus": 0.7 },
          "Random": { "plus": 1.0, "minus": 1.0 },
          "Geom": { "plus": 0, "minus": 0 }
        }
      },
      {
        "label": "DGCN",
        "data": [72.6, 0, 0],
        "backgroundColor": "rgba(255, 159, 64, 0.8)",
        "borderColor": "rgba(255, 159, 64, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0.1, "minus": 0.1 },
          "Random": { "plus": 0, "minus": 0 },
          "Geom": { "plus": 0, "minus": 0 }
        }
      },
      {
        "label": "Geom-GCN",
        "data": [0, 0, 73.68],
        "backgroundColor": "rgba(153, 102, 255, 0.8)",
        "borderColor": "rgba(153, 102, 255, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0, "minus": 0 },
          "Random": { "plus": 0, "minus": 0 },
          "Geom": { "plus": 0.5, "minus": 0.5 }
        }
      },
      {
        "label": "AGNN-w/o share",
        "data": [0, 73.8, 0],
        "backgroundColor": "rgba(255, 206, 86, 0.8)",
        "borderColor": "rgba(255, 206, 86, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0, "minus": 0 },
          "Random": { "plus": 0.7, "minus": 0.7 },
          "Geom": { "plus": 0, "minus": 0 }
        }
      }
    ]
  },
  "options": {
    "plugins": {
      "title": {
        "display": true,
        "text": "Node Classification Accuracy on CiteSeer Dataset",
        "font": { "size": 16 }
      },
      "legend": { "position": "top" }
    },
    "scales": {
      "y": {
        "beginAtZero": false,
        "title": { "display": true, "text": "Accuracy (%)" },
        "min": 60,
        "max": 80
      },
      "x": {
        "title": { "display": true, "text": "Split Type" }
      }
    }
  }
}
```

### PubMed Dataset
```chartjs
{
  "type": "bar",
  "data": {
    "labels": ["Public", "Random", "Geom"],
    "datasets": [
      {
        "label": "BGN",
        "data": [77.5, 85.6, 86.4],
        "backgroundColor": "rgba(54, 162, 235, 0.8)",
        "borderColor": "rgba(54, 162, 235, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 1.7, "minus": 1.7 },
          "Random": { "plus": 0.6, "minus": 0.6 },
          "Geom": { "plus": 0.3, "minus": 0.3 }
        }
      },
      {
        "label": "GCN",
        "data": [79.0, 77.0, 87.0],
        "backgroundColor": "rgba(255, 99, 132, 0.8)",
        "borderColor": "rgba(255, 99, 132, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0, "minus": 0 },
          "Random": { "plus": 1.3, "minus": 1.3 },
          "Geom": { "plus": 0.5, "minus": 0.5 }
        }
      },
      {
        "label": "GAT",
        "data": [79.0, 70.0, 0],
        "backgroundColor": "rgba(75, 192, 192, 0.8)",
        "borderColor": "rgba(75, 192, 192, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0.3, "minus": 0.3 },
          "Random": { "plus": 1.0, "minus": 1.0 },
          "Geom": { "plus": 0, "minus": 0 }
        }
      },
      {
        "label": "Geom-GCN",
        "data": [0, 0, 88.13],
        "backgroundColor": "rgba(153, 102, 255, 0.8)",
        "borderColor": "rgba(153, 102, 255, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0, "minus": 0 },
          "Random": { "plus": 0, "minus": 0 },
          "Geom": { "plus": 0.5, "minus": 0.5 }
        }
      },
      {
        "label": "Boosting-GCN",
        "data": [0, 79.0, 0],
        "backgroundColor": "rgba(255, 206, 86, 0.8)",
        "borderColor": "rgba(255, 206, 86, 1)",
        "borderWidth": 1,
        "errorBars": {
          "Public": { "plus": 0, "minus": 0 },
          "Random": { "plus": 1.0, "minus": 1.0 },
          "Geom": { "plus": 0, "minus": 0 }
        }
      }
    ]
  },
  "options": {
    "plugins": {
      "title": {
        "display": true,
        "text": "Node Classification Accuracy on PubMed Dataset",
        "font": { "size": 16 }
      },
      "legend": { "position": "top" }
    },
    "scales": {
      "y": {
        "beginAtZero": false,
        "title": { "display": true, "text": "Accuracy (%)" },
        "min": 65,
        "max": 95
      },
      "x": {
        "title": { "display": true, "text": "Split Type" }
      }
    }
  }
}
```

## Notes
- Ensure sufficient memory (at least 16 GB RAM) for PubMed due to its larger graph size.
- For customization (e.g., hyperparameter tuning or additional datasets), modify `experiments/config.yaml` before running the script.
- If you encounter issues, check the `logs/` directory for error messages or consult the troubleshooting section in the documentation.
- The visualizations above are representative of the plots generated in the `vis/` directory. Bar charts were chosen for clarity in comparing models across splits, with error bars reflecting standard deviations. Missing data points (e.g., DGCN on random/geom splits) are represented as 0 and omitted in the charts for clarity.

## Contact
For questions or issues, please contact [your.email@example.com] or open an issue on this repository.