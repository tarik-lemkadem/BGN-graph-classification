import os
import numpy as np
import pandas as pd
from collections import defaultdict
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def tabulate_events(dpath):
    summary_iterators = [EventAccumulator(os.path.join(dpath, dname)).Reload() for dname in os.listdir(dpath) if dname.startswith('events')]
    assert len(summary_iterators) == 1
    tags = set(*[si.Tags()['scalars'] for si in summary_iterators])
    
    out = defaultdict(list)
    steps = []

    for tag in tags:
        steps = [e.step for e in summary_iterators[0].Scalars(tag)]
        for events in zip(*[acc.Scalars(tag) for acc in summary_iterators]):
            assert len(set(e.step for e in events)) == 1
            out[tag].append([e.value for e in events])
    return out, steps

def to_csv(dpath):
    dirs = os.listdir(dpath)

    d, steps = tabulate_events(dpath)
    tags, values = zip(*d.items())
    np_values = np.array(values)
    df = pd.DataFrame(dict((f"{tags[i]}", np_values[i][:, 0]) for i in range(np_values.shape[0])), index=steps, columns=tags)
    df.to_csv(os.path.join(dpath, "logger.csv"))

def read_event(path):
    to_csv(path)
    return pd.read_csv(os.path.join(path, "logger.csv"), index_col=0)

def empty_dir(folder):
    if os.path.exists(folder):
        for filename in os.listdir(folder):
            file_path = os.path.join(folder, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print('Failed to delete %s. Reason: %s' % (file_path, e))



def log_run_results_to_file(
    output_path,
    dataset_name,
    split_type,
    val_losses,
    accs,
    durations,
    str_optimizer,
    str_preconditioner,
    lr,
    weight_decay,
    epochs,
    runs,
    early_stopping,
    momentum=None,
    eps=None,
    update_freq=None,
    gamma=None,
    alpha=None,
    hyperparam=None
):
    from statistics import mean, stdev

    def format_value(val):
        return f"{val:.4f}" if isinstance(val, float) else str(val)

    # Aggregate stats
    mean_val_loss = mean(val_losses)
    mean_acc = 100 * mean(accs)
    std_acc = 100 * stdev(accs) if len(accs) > 1 else 0.0
    mean_time = mean(durations)

    # New header order (metrics first)
    headers = [
        "Test Acc (%)", "± Std", "Val Loss", "Time (s)",
        "Dataset", "Split", "Runs", "Epochs", "Optimizer", "Preconditioner", "LR", "Weight Decay",
        "Early Stop", "Momentum", "Eps", "Update Freq", "Gamma", "Alpha", "Hyperparam"
    ]
    values = [
        f"{mean_acc:.2f}", f"{std_acc:.2f}", f"{mean_val_loss:.4f}", f"{mean_time:.3f}",
        dataset_name, split_type, runs, epochs, str_optimizer, str_preconditioner, format_value(lr), format_value(weight_decay),
        early_stopping, format_value(momentum), format_value(eps), format_value(update_freq), format_value(gamma),
        format_value(alpha), str(hyperparam)
    ]

    # Format markdown table

    if not os.path.exists(os.path.exists(output_path)):
        table = "| " + " | ".join(headers) + " |\n"
        table += "| " + " | ".join(["---"] * len(headers)) + " |\n"
        table += "| " + " | ".join(map(str, values)) + " |\n"
        mode = "w"
    else:
        table = "| " + " | ".join(map(str, values)) + " |\n"

        mode = "a"

    with open(output_path, mode) as f:
        f.write(table )

    print(f"✅ Results written to: {output_path}")


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import torch
import os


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
        out = model(data.x, data.edge_index)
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
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Class Distribution Analysis - {dataset_name} ({split_type})',
                 fontsize=16, fontweight='bold')

    # Plot for each split
    for idx, (split_name, (labels, preds)) in enumerate(splits_data.items()):
        if idx < 4:  # Maximum 4 subplots
            ax = axes[idx // 2, idx % 2]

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
        axes[idx // 2, idx % 2].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/class_distribution_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{save_dir}/class_distribution_comparison.pdf', dpi=300, bbox_inches='tight')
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
    plt.savefig(f'{save_dir}/class_distribution_pie_charts.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{save_dir}/class_distribution_pie_charts.pdf', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Confusion Matrix (for test set if available)
    if 'Test' in splits_data or len(splits_data) == 1:
        test_data = splits_data.get('Test', list(splits_data.values())[0])
        test_labels, test_preds = test_data

        from sklearn.metrics import confusion_matrix, classification_report

        cm = confusion_matrix(test_labels, test_preds)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {dataset_name} ({split_type})',
                  fontweight='bold', pad=20)
        plt.xlabel('Predicted Class')
        plt.ylabel('True Class')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{save_dir}/confusion_matrix.pdf', dpi=300, bbox_inches='tight')
        plt.close()

        # Generate and save classification report
        report = classification_report(test_labels, test_preds,
                                       target_names=class_names,
                                       output_dict=True)

        # Convert to DataFrame for better visualization
        report_df = pd.DataFrame(report).transpose()

        # Save classification report
        report_df.to_csv(f'{save_dir}/classification_report.csv')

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
        plt.savefig(f'{save_dir}/classification_metrics.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{save_dir}/classification_metrics.pdf', dpi=300, bbox_inches='tight')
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
    plt.savefig(f'{save_dir}/class_imbalance_analysis.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{save_dir}/class_imbalance_analysis.pdf', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Class distribution visualizations saved in '{save_dir}' directory:")
    print("  - class_distribution_comparison.png/pdf")
    print("  - class_distribution_pie_charts.png/pdf")
    print("  - confusion_matrix.png/pdf")
    print("  - classification_metrics.png/pdf")
    print("  - class_imbalance_analysis.png/pdf")
    print("  - classification_report.csv")

    return report_df if 'Test' in splits_data or len(splits_data) == 1 else None


# Example usage function to integrate with your training loop
def get_best_model_and_visualize(
        models_results,  # List of (model, metrics) tuples from your runs
        data,
        dataset_name,
        split_type,
        metric='test_f1',  # Metric to determine best model
        class_names=None
):
    """
    Find the best model based on specified metric and create visualizations

    Args:
        models_results: List of tuples [(model, {'test_f1': score, 'test_acc': acc, ...})]
        data: Dataset object
        dataset_name: Name of dataset
        split_type: Split type
        metric: Metric to determine best model ('test_f1', 'test_acc', etc.)
        class_names: Optional list of class names
    """

    # Find best model
    best_model, best_metrics = max(models_results, key=lambda x: x[1][metric])

    print(f"Best model selected based on {metric}: {best_metrics[metric]:.4f}")

    # Create visualizations for best model
    report = visualize_class_distribution(
        model=best_model,
        data=data,
        dataset_name=dataset_name,
        split_type=split_type,
        class_names=class_names
    )

    return best_model, best_metrics, report


# Integration helper function for your existing training loop
def integrate_with_training_loop():
    """
    Example of how to integrate this with your existing training code
    """
    print("""
    # Integration example - add this to your training loop:

    # After your training loop, collect models and results
    models_and_results = []

    # In your training loop, after each run:
    # models_and_results.append((model.state_dict(), {
    #     'test_f1': t_f1.mean().item(),
    #     'test_acc': acc.mean().item(),
    #     'val_f1': v_f1.mean().item()
    # }))

    # After all runs, find best model and visualize:
    # best_model_dict, best_metrics, report = get_best_model_and_visualize(
    #     models_and_results,
    #     data,
    #     dataset.name,
    #     split,
    #     metric='test_f1'
    # )
    """)


# Run integration example
integrate_with_training_loop()