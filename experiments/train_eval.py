from __future__ import division

import time
import os
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from torch import tensor
from torch.utils.tensorboard import SummaryWriter
import utils as ut
import psgd
from tqdm import tqdm

from sklearn.metrics import f1_score, precision_score, recall_score

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

path_runs = "runs"

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import torch
import os
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm
import time
from torch import tensor
from torch.utils.tensorboard import SummaryWriter


def run(
    dataset, 
    model,
    split,
    str_optimizer, 
    str_preconditioner, 
    runs, 
    epochs, 
    lr, 
    weight_decay, 
    early_stopping,  
    logger, 
    momentum,
    eps,
    update_freq,
    gamma,
    alpha,
    hyperparam,
    save_dir='vis',
    class_names=None,
    visualize_classes=True
    ):
    if logger is not None:
        if hyperparam:
            logger += f"-{hyperparam}{eval(hyperparam)}"
        path_logger = os.path.join(path_runs, logger)
        print(f"path logger: {path_logger}")

        ut.empty_dir(path_logger)
        logger = SummaryWriter(log_dir=os.path.join(path_runs, logger)) if logger is not None else None

    val_losses, accs, val_f1s, test_f1s, durations = [], [], [], [], []
    models_and_results = []  # Store models for visualization

    torch.manual_seed(42)
    for i_run in range(runs):
        data = dataset[0]
        data = data.to(device)

        model.to(device).reset_parameters()
        if str_preconditioner == 'KFAC':

            preconditioner = psgd.KFAC(
                model,
                eps,
                sua=False,
                pi=False,
                update_freq=update_freq,
                alpha=alpha if alpha is not None else 1.,
                constraint_norm=False
            )
        else:
            preconditioner = None

        if str_optimizer == 'Adam':
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif str_optimizer == 'SGD':
            optimizer = torch.optim.SGD(
                model.parameters(),
                lr=lr,
                momentum=momentum,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t_start = time.perf_counter()

        best_val_loss = float('inf')
        test_acc = 0
        test_f1 = 0
        val_f1 = 0
        val_loss_history = []

        for epoch in tqdm(range(1, epochs + 1)):
            lam = (float(epoch) / float(epochs)) ** gamma if gamma is not None else 0.
            train(model, optimizer, data, preconditioner, lam)
            eval_info = evaluate(model, data)
            eval_info['epoch'] = int(epoch)
            eval_info['run'] = int(i_run + 1)
            eval_info['time'] = time.perf_counter() - t_start
            eval_info['eps'] = eps
            eval_info['update-freq'] = update_freq

            if gamma is not None:
                eval_info['gamma'] = gamma

            if alpha is not None:
                eval_info['alpha'] = alpha

            if logger is not None:
                for k, v in eval_info.items():
                    logger.add_scalar(k, v, global_step=epoch)

            if eval_info['val loss'] < best_val_loss:
                best_val_loss = eval_info['val loss']
                test_acc = eval_info['test acc']
                test_f1 = eval_info['test f1']
                val_f1 = eval_info['val f1']

            val_loss_history.append(eval_info['val loss'])
            if early_stopping > 0 and epoch > epochs // 2:
                tmp = tensor(val_loss_history[-(early_stopping + 1):-1])
                if eval_info['val loss'] > tmp.mean().item():
                    break

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t_end = time.perf_counter()

        val_losses.append(best_val_loss)
        accs.append(test_acc)
        test_f1s.append(test_f1)
        val_f1s.append(val_f1)
        durations.append(t_end - t_start)

        # Store model state and results for visualization
        models_and_results.append((
            model.state_dict().copy(),
            {
                'test_f1': test_f1,
                'test_acc': test_acc,
                'val_f1': val_f1,
                'val_loss': best_val_loss
            }
        ))

    if logger is not None:
        logger.close()

    loss, acc, v_f1, t_f1, duration = tensor(val_losses), tensor(accs), tensor(val_f1s), tensor(test_f1s), tensor(
        durations)
    print(
        '\033[94mVal Loss:\033[0m {:.4f}, '
        '\033[92mVal F1:\033[0m {:.2f} ± {:.2f}, '
        '\033[93mTest Accuracy:\033[0m {:.2f} ± {:.2f}, '
        '\033[91mTest F1:\033[0m {:.2f} ± {:.2f}, '
        '\033[95mDuration:\033[0m {:.3f} sec'.format(
            loss.mean().item(),
            100 * v_f1.mean().item(),
            100 * v_f1.std().item(),
            100 * acc.mean().item(),
            100 * acc.std().item(),
            100 * t_f1.mean().item(),
            100 * t_f1.std().item(),
            duration.mean().item())
    )

    save_results('GBN',
                 dataset.name,
                 split,
                 loss.mean().item(),
                 v_f1.mean().item(),
                 v_f1.std().item(),
                 acc.mean().item(),
                 acc.std().item(),
                 t_f1.mean().item(),
                 t_f1.std().item(),
                 duration.mean().item())

    print(f"accuracies: {acc.tolist()}")
    ut.log_run_results_to_file(
        output_path='results.md',
        dataset_name=dataset.name if hasattr(dataset, 'name') else 'unknown',
        split_type=split,  # e.g., 'public' or 'complete'
        val_losses=val_losses,
        accs=accs,
        durations=durations,
        str_optimizer=str_optimizer,
        str_preconditioner=str_preconditioner,
        lr=lr,
        weight_decay=weight_decay,
        epochs=epochs,
        runs=runs,
        early_stopping=early_stopping,
        momentum=momentum,
        eps=eps,
        update_freq=update_freq,
        gamma=gamma,
        alpha=alpha,
        hyperparam=hyperparam
    )

    # Visualize class distribution for best model
    if visualize_classes and len(models_and_results) > 0:
        print("\n" + "=" * 50)
        print("GENERATING CLASS DISTRIBUTION VISUALIZATIONS")
        print("=" * 50)

        #try:
            # Find best model based on test F1 score
        best_state_dict, best_metrics = max(models_and_results, key=lambda x: x[1]['test_f1'])

        print(f"Best model selected based on test F1: {best_metrics['test_f1']:.4f}")
        print(f"Best model test accuracy: {best_metrics['test_acc']:.4f}")

        # Load best model
        model.load_state_dict(best_state_dict)
        model.eval()

        # Generate visualizations
        report = visualize_class_distribution(
            model=model,
            data=data,
            dataset_name=dataset.name if hasattr(dataset, 'name') else 'Unknown',
            split_type=split,
            class_names=class_names,
            save_dir=save_dir
        )

        # except Exception as e:
        #     print(f"Error generating class distribution visualizations: {e}")
        #     print("Continuing without visualizations...")


def visualize_class_distribution(
        model,
        data,
        dataset_name,
        split_type,
        save_dir='vis',
        class_names=None,
        show_predictions=True
):
    """
    Visualize class distribution for the best model including:
    1. True class distribution
    2. Predicted class distribution
    3. Confusion matrix
    4. Class-wise performance metrics

    Args:
        model: Trained PyTorch model
        data: Dataset object with node features and labels
        dataset_name: Name of the dataset
        split_type: Type of split ('public', 'complete', etc.)
        save_dir: Directory to save visualizations
        class_names: List of class names (optional)
        show_predictions: Whether to show prediction distributions
    """

    # Create save directory
    os.makedirs(save_dir, exist_ok=True)

    # Set model to evaluation mode
    model.eval()

    # Get predictions
    with torch.no_grad():
        out = model(data)
        pred = out.argmax(dim=-1)

    # Extract labels and predictions based on split
    if hasattr(data, 'train_mask') and hasattr(data, 'val_mask') and hasattr(data, 'test_mask'):
        # Graph-based data with masks
        train_labels = data.y[data.train_mask].cpu().numpy()
        val_labels = data.y[data.val_mask].cpu().numpy()
        test_labels = data.y[data.test_mask].cpu().numpy()

        train_preds = pred[data.train_mask].cpu().numpy()
        val_preds = pred[data.val_mask].cpu().numpy()
        test_preds = pred[data.test_mask].cpu().numpy()

        splits_data = {
            'Train': (train_labels, train_preds),
            'Validation': (val_labels, val_preds),
            'Test': (test_labels, test_preds)
        }
    else:
        # Fallback: use all data
        all_labels = data.y.cpu().numpy()
        all_preds = pred.cpu().numpy()
        splits_data = {
            'All Data': (all_labels, all_preds)
        }

    # Determine number of classes
    all_labels_combined = np.concatenate([labels for labels, _ in splits_data.values()])
    n_classes = len(np.unique(all_labels_combined))

    # Generate class names if not provided
    if class_names is None:
        class_names = [f'Class {i}' for i in range(n_classes)]

    # Color palette for classes
    colors = plt.cm.Set3(np.linspace(0, 1, n_classes))

    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.size': 10,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10
    })

    # 1. Overall Class Distribution Comparison
    fig, axes = plt.subplots(2, 3, figsize=(15, 12))
    fig.suptitle(f'Class Distribution Analysis - {dataset_name} ({split_type})',
                 fontsize=16, fontweight='bold')

    # Plot for each split
    for idx, (split_name, (labels, preds)) in enumerate(splits_data.items()):
        if idx < 4:  # Maximum 4 subplots
            ax = axes[idx // 3, idx % 3]

            # Count true labels
            label_counts = Counter(labels)
            pred_counts = Counter(preds) if show_predictions else None

            classes = list(range(n_classes))
            true_counts = [label_counts.get(i, 0) for i in classes]
            pred_counts_list = [pred_counts.get(i, 0) for i in classes] if pred_counts else None

            x = np.arange(len(classes))
            width = 0.35

            # Plot true distribution
            bars1 = ax.bar(x - width / 2, true_counts, width,
                           label='True Labels', alpha=0.8,
                           color=colors)

            # Plot predicted distribution if requested
            if show_predictions and pred_counts_list:
                bars2 = ax.bar(x + width / 2, pred_counts_list, width,
                               label='Predictions', alpha=0.8,
                               color=colors, hatch='///')

            # Add value labels on bars
            for bar in bars1:
                height = bar.get_height()
                ax.annotate(f'{int(height)}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=9)

            if show_predictions and pred_counts_list:
                for bar in bars2:
                    height = bar.get_height()
                    ax.annotate(f'{int(height)}',
                                xy=(bar.get_x() + bar.get_width() / 2, height),
                                xytext=(0, 3),
                                textcoords="offset points",
                                ha='center', va='bottom', fontsize=9)

            ax.set_title(f'{split_name} Set Distribution', fontweight='bold')
            ax.set_xlabel('Class')
            ax.set_ylabel('Count')
            ax.set_xticks(x)
            ax.set_xticklabels(class_names, rotation=45, ha='right')
            ax.legend()
            ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for idx in range(len(splits_data), 4):
        axes[idx // 3, idx % 3].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/{dataset_name}-{split_type}-class_distribution_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{save_dir}/{dataset_name}-{split_type}-class_distribution_comparison.pdf', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Pie Charts for Class Distribution
    n_splits = len(splits_data)
    fig, axes = plt.subplots(1, n_splits, figsize=(5 * n_splits, 5))
    if n_splits == 1:
        axes = [axes]

    fig.suptitle(f'Class Distribution Pie Charts - {dataset_name} ({split_type})',
                 fontsize=16, fontweight='bold')

    for idx, (split_name, (labels, preds)) in enumerate(splits_data.items()):
        ax = axes[idx]

        label_counts = Counter(labels)
        counts = [label_counts.get(i, 0) for i in range(n_classes)]

        # Create pie chart
        wedges, texts, autotexts = ax.pie(counts, labels=class_names, autopct='%1.1f%%',
                                          colors=colors, startangle=90)

        # Enhance text
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')

        ax.set_title(f'{split_name} Set', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{save_dir}/{dataset_name}-{split_type}-class_distribution_pie_charts.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{save_dir}/{dataset_name}-{split_type}-class_distribution_pie_charts.pdf', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Confusion Matrix (for test set if available)
    if 'Test' in splits_data or len(splits_data) == 1:
        test_data = splits_data.get('Test', list(splits_data.values())[0])
        test_labels, test_preds = test_data

        cm = confusion_matrix(test_labels, test_preds)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {dataset_name} ({split_type})',
                  fontweight='bold', pad=20)
        plt.xlabel('Predicted Class')
        plt.ylabel('True Class')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/{dataset_name}-{split_type}-confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{save_dir}/{dataset_name}-{split_type}-confusion_matrix.pdf', dpi=300, bbox_inches='tight')
        plt.close()

        # Generate and save classification report
        report = classification_report(test_labels, test_preds,
                                       target_names=class_names,
                                       output_dict=True)

        # Convert to DataFrame for better visualization
        report_df = pd.DataFrame(report).transpose()

        # Save classification report
        report_df.to_csv(f'{save_dir}/{dataset_name}-{split_type}-classification_report.csv')

        # Visualize classification metrics
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Precision, Recall, F1-Score by class
        metrics = ['precision', 'recall', 'f1-score']
        class_metrics = report_df.iloc[:-3]  # Exclude avg rows

        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            bars = ax.bar(range(len(class_names)), class_metrics[metric],
                          color=colors, alpha=0.8)

            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=9)

            ax.set_title(f'{metric.capitalize()} by Class', fontweight='bold')
            ax.set_xlabel('Class')
            ax.set_ylabel(metric.capitalize())
            ax.set_xticks(range(len(class_names)))
            ax.set_xticklabels(class_names, rotation=45, ha='right')
            ax.set_ylim(0, 1.1)
            ax.grid(True, alpha=0.3)

        plt.suptitle(f'Classification Metrics by Class - {dataset_name} ({split_type})',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/{dataset_name}-{split_type}-classification_metrics.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{save_dir}/{dataset_name}-{split_type}-classification_metrics.pdf', dpi=300, bbox_inches='tight')
        plt.close()

    # 4. Class Imbalance Analysis
    plt.figure(figsize=(12, 6))

    # Calculate class imbalance ratio
    all_labels = np.concatenate([labels for labels, _ in splits_data.values()])
    label_counts = Counter(all_labels)
    total_samples = len(all_labels)

    class_ratios = [label_counts.get(i, 0) / total_samples for i in range(n_classes)]

    bars = plt.bar(range(n_classes), class_ratios, color=colors, alpha=0.8)

    # Add percentage labels
    for bar in bars:
        height = bar.get_height()
        plt.annotate(f'{height * 100:.1f}%',
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3),
                     textcoords="offset points",
                     ha='center', va='bottom', fontsize=10)

    plt.title(f'Class Imbalance Analysis - {dataset_name} ({split_type})',
              fontweight='bold', pad=20)
    plt.xlabel('Class')
    plt.ylabel('Proportion of Total Samples')
    plt.xticks(range(n_classes), class_names, rotation=45, ha='right')

    # Add horizontal line for balanced distribution
    balanced_ratio = 1.0 / n_classes
    plt.axhline(y=balanced_ratio, color='red', linestyle='--', alpha=0.7,
                label=f'Balanced ({balanced_ratio * 100:.1f}%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{dataset_name}-{split_type}-class_imbalance_analysis.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{save_dir}/{dataset_name}-{split_type}-class_imbalance_analysis.pdf', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\nClass distribution visualizations saved in '{save_dir}' directory:")
    print("  - class_distribution_comparison.png/pdf")
    print("  - class_distribution_pie_charts.png/pdf")
    print("  - confusion_matrix.png/pdf")
    print("  - classification_metrics.png/pdf")
    print("  - class_imbalance_analysis.png/pdf")
    print("  - classification_report.csv")

    return report_df if 'Test' in splits_data or len(splits_data) == 1 else None


def train(model, optimizer, data, preconditioner=None, lam=0.):
    model.train()
    optimizer.zero_grad()
    out = model(data)
    label = out.max(1)[1]
    label[data.train_mask] = data.y[data.train_mask]
    label.requires_grad = False
    
    loss = F.nll_loss(out[data.train_mask], label[data.train_mask])
    loss += lam * F.nll_loss(out[~data.train_mask], label[~data.train_mask])
    
    loss.backward(retain_graph=True)
    if preconditioner:
        preconditioner.step(lam=lam)
    optimizer.step()

def evaluate(model, data):
    model.eval()

    with torch.no_grad():
        logits = model(data)

    outs = {}
    for key in ['train', 'val', 'test']:
        mask = data['{}_mask'.format(key)]
        y_true = data.y[mask].cpu().numpy()
        y_pred = logits[mask].max(1)[1].cpu().numpy()

        loss = F.nll_loss(logits[mask], data.y[mask]).item()
        acc = (y_pred == y_true).sum() / len(y_true)

        # Compute metrics (use `average='macro'` for multi-class classification)
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_true, y_pred, average='macro', zero_division=0)

        outs[f'{key} loss'] = loss
        outs[f'{key} acc'] = acc
        outs[f'{key} f1'] = f1
        outs[f'{key} precision'] = precision
        outs[f'{key} recall'] = recall

    return outs


import os
import pandas as pd


def save_results(method, dataset, split, val_loss, val_f1, val_f1_std, test_accuracy, test_accuracy_std, test_f1, test_f1_std,
                 duration, md_file='run_results.md', csv_file='run_results.csv'):
    """
    Save node classification results to Markdown and CSV files, appending for multiple runs.

    Args:
        dataset (str): Dataset name (e.g., 'Cora').
        split (str): Split type (e.g., 'Public').
        val_loss (float): Validation loss.
        val_f1 (float): Validation F1-score mean.
        val_f1_std (float): Validation F1-score standard deviation.
        test_accuracy (float): Test accuracy mean.
        test_accuracy_std (float): Test accuracy standard deviation.
        test_f1 (float): Test F1-score mean.
        test_f1_std (float): Test F1-score standard deviation.
        duration (float): Duration in seconds.
        md_file (str): Path to Markdown file.
        csv_file (str): Path to CSV file.
    """
    # Print results in the specified format
    print(
        '\033[94mVal Loss:\033[0m {:.4f}, '
        '\033[92mVal F1:\033[0m {:.2f} ± {:.2f}, '
        '\033[93mTest Accuracy:\033[0m {:.2f} ± {:.2f}, '
        '\033[91mTest F1:\033[0m {:.2f} ± {:.2f}, '
        '\033[95mDuration:\033[0m {:.3f} sec'.format(
            val_loss,
            100 * val_f1,
            100 * val_f1_std,
            100 * test_accuracy,
            100 * test_accuracy_std,
            100 * test_f1,
            100 * test_f1_std,
            duration
        )
    )

    # Prepare data for saving
    data = {
        'Method': [method],
        'Dataset': [dataset],
        'Split': [split],
        'Val Loss': [val_loss],
        'Val F1 (%)': [100 * val_f1],
        'Val F1 Std (%)': [100 * val_f1_std],
        'Test Accuracy (%)': [100 * test_accuracy],
        'Test Accuracy Std (%)': [100 * test_accuracy_std],
        'Test F1 (%)': [100 * test_f1],
        'Test F1 Std (%)': [100 * test_f1_std],
        'Duration (sec)': [duration]
    }
    df = pd.DataFrame(data)

    # Append to CSV file
    if os.path.exists(csv_file):
        existing_df = pd.read_csv(csv_file)
        df = pd.concat([existing_df, df], ignore_index=True)
    df.to_csv(csv_file, index=False)

    # Append to Markdown file
    md_row = f"| {dataset} | {split} | {val_loss:.4f} | {100 * val_f1:.2f} ± {100 * val_f1_std:.2f} | {100 * test_accuracy:.2f} ± {100 * test_accuracy_std:.2f} | {100 * test_f1:.2f} ± {100 * test_f1_std:.2f} | {duration:.3f} |\n"
    if not os.path.exists(md_file):
        md_content = """# GBM Node Classification Results

| Method  | Dataset | Split | Val Loss | Val F1 (%) | Test Accuracy (%) | Test F1 (%) | Duration (sec) |
|---------|---------|-------|----------|------------|-------------------|-------------|---------------|
"""
        with open(md_file, 'w') as f:
            f.write(md_content)
    with open(md_file, 'a') as f:
        f.write(md_row)

