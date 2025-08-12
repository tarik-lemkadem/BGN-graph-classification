import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from matplotlib.patches import Rectangle
import warnings

warnings.filterwarnings('ignore')

# Set style for better visuals
#plt.style.use('dark_background')
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


class KStepsAblationVisualizer:
    def __init__(self):
        """Initialize the visualizer with the ablation study data"""
        self.steps = [1, 2, 3, 4, 5, 7, 10, 15, 20, 25]

        # Data organized by split (renamed: fixed -> geom-gcn, full -> random, public -> public)
        self.data = {
            'geom-gcn': [
                {'steps': 1, 'val_loss': 1.2603, 'val_f1': 85.33, 'test_accuracy': 84.71, 'test_f1': 83.87,
                 'duration': 81.870},
                {'steps': 2, 'val_loss': 1.2639, 'val_f1': 86.56, 'test_accuracy': 84.53, 'test_f1': 83.36,
                 'duration': 78.367},
                {'steps': 3, 'val_loss': 1.2619, 'val_f1': 85.53, 'test_accuracy': 85.82, 'test_f1': 84.64,
                 'duration': 61.508},
                {'steps': 4, 'val_loss': 1.2601, 'val_f1': 85.54, 'test_accuracy': 84.16, 'test_f1': 83.18,
                 'duration': 67.351},
                {'steps': 5, 'val_loss': 1.2603, 'val_f1': 84.54, 'test_accuracy': 83.61, 'test_f1': 82.32,
                 'duration': 71.850},
                {'steps': 7, 'val_loss': 1.2618, 'val_f1': 86.44, 'test_accuracy': 85.45, 'test_f1': 84.77,
                 'duration': 85.947},
                {'steps': 10, 'val_loss': 1.2588, 'val_f1': 87.44, 'test_accuracy': 84.90, 'test_f1': 83.85,
                 'duration': 101.341},
                {'steps': 15, 'val_loss': 1.2615, 'val_f1': 86.18, 'test_accuracy': 83.06, 'test_f1': 82.00,
                 'duration': 130.009},
                {'steps': 20, 'val_loss': 1.2621, 'val_f1': 86.02, 'test_accuracy': 84.71, 'test_f1': 83.38,
                 'duration': 158.724},
                {'steps': 25, 'val_loss': 1.2651, 'val_f1': 86.52, 'test_accuracy': 84.53, 'test_f1': 83.13,
                 'duration': 188.220}
            ],
            'public': [
                {'steps': 1, 'val_loss': 1.3724, 'val_f1': 77.98, 'test_accuracy': 78.30, 'test_f1': 77.16,
                 'duration': 52.432},
                {'steps': 2, 'val_loss': 1.3613, 'val_f1': 77.91, 'test_accuracy': 77.80, 'test_f1': 76.64,
                 'duration': 62.481},
                {'steps': 3, 'val_loss': 1.3728, 'val_f1': 75.45, 'test_accuracy': 79.30, 'test_f1': 78.11,
                 'duration': 62.681},
                {'steps': 4, 'val_loss': 1.3763, 'val_f1': 76.62, 'test_accuracy': 79.10, 'test_f1': 78.57,
                 'duration': 66.106},
                {'steps': 5, 'val_loss': 1.3683, 'val_f1': 78.29, 'test_accuracy': 81.30, 'test_f1': 79.93,
                 'duration': 71.591},
                {'steps': 7, 'val_loss': 1.3806, 'val_f1': 75.72, 'test_accuracy': 77.40, 'test_f1': 76.71,
                 'duration': 81.074},
                {'steps': 10, 'val_loss': 1.3728, 'val_f1': 76.50, 'test_accuracy': 78.20, 'test_f1': 77.18,
                 'duration': 98.142},
                {'steps': 15, 'val_loss': 1.3712, 'val_f1': 74.74, 'test_accuracy': 79.80, 'test_f1': 78.55,
                 'duration': 126.408},
                {'steps': 20, 'val_loss': 1.3727, 'val_f1': 76.33, 'test_accuracy': 76.10, 'test_f1': 75.72,
                 'duration': 153.507},
                {'steps': 25, 'val_loss': 1.3724, 'val_f1': 76.58, 'test_accuracy': 77.70, 'test_f1': 76.27,
                 'duration': 198.301}
            ],
            'random': [
                {'steps': 1, 'val_loss': 1.3151, 'val_f1': 72.90, 'test_accuracy': 78.80, 'test_f1': 70.92,
                 'duration': 78.349},
                {'steps': 2, 'val_loss': 1.2668, 'val_f1': 86.47, 'test_accuracy': 85.90, 'test_f1': 84.85,
                 'duration': 63.251},
                {'steps': 3, 'val_loss': 1.2695, 'val_f1': 87.33, 'test_accuracy': 84.90, 'test_f1': 83.84,
                 'duration': 63.726},
                {'steps': 4, 'val_loss': 1.2687, 'val_f1': 87.01, 'test_accuracy': 84.90, 'test_f1': 83.76,
                 'duration': 67.727},
                {'steps': 5, 'val_loss': 1.2676, 'val_f1': 85.73, 'test_accuracy': 86.30, 'test_f1': 85.10,
                 'duration': 72.184},
                {'steps': 7, 'val_loss': 1.3141, 'val_f1': 74.51, 'test_accuracy': 80.30, 'test_f1': 73.13,
                 'duration': 81.419},
                {'steps': 10, 'val_loss': 1.2700, 'val_f1': 87.26, 'test_accuracy': 85.30, 'test_f1': 83.80,
                 'duration': 97.647},
                {'steps': 15, 'val_loss': 1.2687, 'val_f1': 85.21, 'test_accuracy': 85.30, 'test_f1': 84.09,
                 'duration': 125.266},
                {'steps': 20, 'val_loss': 1.2682, 'val_f1': 85.55, 'test_accuracy': 85.30, 'test_f1': 84.13,
                 'duration': 152.736},
                {'steps': 25, 'val_loss': 1.2661, 'val_f1': 86.03, 'test_accuracy': 84.70, 'test_f1': 83.35,
                 'duration': 183.008}
            ]
        }

        # Convert to DataFrame for easier manipulation
        self.df = self._create_dataframe()

        # Color scheme for splits
        self.colors = {
            'geom-gcn': '#8884d8',
            'public': '#82ca9d',
            'random': '#ffc658'
        }

    def _create_dataframe(self):
        """Convert the nested data structure to a pandas DataFrame"""
        rows = []
        for split, split_data in self.data.items():
            for row in split_data:
                row['split'] = split
                rows.append(row)
        return pd.DataFrame(rows)

    def plot_performance_vs_steps(self, metric='test_f1', splits=None, figsize=(12, 8)):
        """
        Plot performance metric vs k-steps for different splits

        Args:
            metric: Metric to plot ('test_f1', 'test_accuracy', 'val_f1', 'val_loss', 'duration')
            splits: List of splits to include (default: all)
            figsize: Figure size tuple
        """
        if splits is None:
            splits = list(self.data.keys())

        plt.figure(figsize=figsize, facecolor='#111827')
        ax = plt.gca()
        ax.set_facecolor('#1f2937')

        # Plot each split
        for split in splits:
            split_data = self.df[self.df['split'] == split]
            plt.plot(split_data['steps'], split_data[metric],
                     marker='o', linewidth=3, markersize=8,
                     color=self.colors[split], label=split.upper(),
                     markerfacecolor=self.colors[split], markeredgecolor='white', markeredgewidth=2)

        plt.xlabel('K-Steps', fontsize=14, color='white')

        # Set y-label based on metric
        ylabel_map = {
            'test_f1': 'Test F1 Score (%)',
            'test_accuracy': 'Test Accuracy (%)',
            'val_f1': 'Validation F1 Score (%)',
            'val_loss': 'Validation Loss',
            'duration': 'Duration (seconds)'
        }
        plt.ylabel(ylabel_map.get(metric, metric), fontsize=14, color='white')

        plt.title('K-Steps Ablation Study - Performance vs Steps\nCORA Dataset',
                  fontsize=16, fontweight='bold', color='white', pad=20)
        plt.legend(fontsize=12, framealpha=0.9)
        plt.grid(True, alpha=0.3, color='gray')

        # Style the plot
        ax.spines['bottom'].set_color('white')
        ax.spines['top'].set_color('white')
        ax.spines['right'].set_color('white')
        ax.spines['left'].set_color('white')
        ax.tick_params(colors='white')

        plt.tight_layout()
        return plt.gcf()

    def plot_performance_vs_duration(self, metric='test_f1', splits=None, figsize=(12, 8)):
        """
        Plot performance metric vs duration (efficiency analysis)

        Args:
            metric: Performance metric to plot
            splits: List of splits to include (default: all)
            figsize: Figure size tuple
        """
        if splits is None:
            splits = list(self.data.keys())

        plt.figure(figsize=figsize, facecolor='#111827')
        ax = plt.gca()
        ax.set_facecolor('#1f2937')

        # Plot each split
        for split in splits:
            split_data = self.df[self.df['split'] == split]
            scatter = plt.scatter(split_data['duration'], split_data[metric],
                                  s=100, alpha=0.7, color=self.colors[split],
                                  label=split.upper(), edgecolors='white', linewidth=1)

            # Add step annotations
            for _, row in split_data.iterrows():
                plt.annotate(f"{int(row['steps'])}",
                             (row['duration'], row[metric]),
                             xytext=(5, 5), textcoords='offset points',
                             fontsize=9, color='white', fontweight='bold')

        plt.xlabel('Duration (seconds)', fontsize=14, color='white')

        ylabel_map = {
            'test_f1': 'Test F1 Score (%)',
            'test_accuracy': 'Test Accuracy (%)',
            'val_f1': 'Validation F1 Score (%)',
            'val_loss': 'Validation Loss',
            'duration': 'Duration (seconds)'
        }
        plt.ylabel(ylabel_map.get(metric, metric), fontsize=14, color='white')

        plt.title('K-Steps Ablation Study - Performance vs Duration\nCORA Dataset (Numbers = K-Steps)',
                  fontsize=16, fontweight='bold', color='white', pad=20)
        plt.legend(fontsize=12, framealpha=0.9)
        plt.grid(True, alpha=0.3, color='gray')

        # Style the plot
        ax.spines['bottom'].set_color('white')
        ax.spines['top'].set_color('white')
        ax.spines['right'].set_color('white')
        ax.spines['left'].set_color('white')
        ax.tick_params(colors='white')

        plt.tight_layout()
        return plt.gcf()

    def plot_comprehensive_analysis(self, figsize=(20, 12)):
        """
        Create a comprehensive multi-panel visualization
        """
        fig = plt.figure(figsize=figsize, facecolor='#111827')

        # Define metrics to plot
        metrics = [
            ('test_f1', 'Test F1 Score (%)'),
            ('test_accuracy', 'Test Accuracy (%)'),
            ('val_f1', 'Validation F1 Score (%)'),
            ('duration', 'Duration (seconds)')
        ]

        for i, (metric, title) in enumerate(metrics):
            ax = plt.subplot(2, 2, i + 1)
            ax.set_facecolor('#1f2937')

            # Plot each split
            for split in self.data.keys():
                split_data = self.df[self.df['split'] == split]
                plt.plot(split_data['steps'], split_data[metric],
                         marker='o', linewidth=2, markersize=6,
                         color=self.colors[split], label=split.upper(),
                         markerfacecolor=self.colors[split], markeredgecolor='white')

            plt.xlabel('K-Steps', fontsize=12, color='white')
            plt.ylabel(title, fontsize=12, color='white')
            plt.title(title, fontsize=14, fontweight='bold', color='white')
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3, color='gray')

            # Style
            ax.spines['bottom'].set_color('white')
            ax.spines['top'].set_color('white')
            ax.spines['right'].set_color('white')
            ax.spines['left'].set_color('white')
            ax.tick_params(colors='white')

        plt.suptitle('K-Steps Ablation Study - Comprehensive Analysis\nCORA Dataset',
                     fontsize=18, fontweight='bold', color='white', y=0.98)
        plt.tight_layout()
        return fig

    def plot_heatmap(self, metric='test_f1', figsize=(10, 6)):
        """
        Create a heatmap showing performance across steps and splits
        """
        # Pivot the data for heatmap
        pivot_data = self.df.pivot(index='split', columns='steps', values=metric)

        plt.figure(figsize=figsize, facecolor='#111827')
        ax = plt.gca()

        # Create heatmap
        sns.heatmap(pivot_data, annot=True, fmt='.2f', cmap='viridis',
                    cbar_kws={'label': f'{metric.replace("_", " ").title()}'})

        plt.title(f'Performance Heatmap: {metric.replace("_", " ").title()}\nCORA Dataset',
                  fontsize=16, fontweight='bold', color='white', pad=20)
        plt.xlabel('K-Steps', fontsize=14, color='white')
        plt.ylabel('Data Split', fontsize=14, color='white')

        # Style
        ax.tick_params(colors='white')
        plt.tight_layout()
        return plt.gcf()

    def generate_statistics_report(self):
        """
        Generate a comprehensive statistics report
        """
        print("=" * 80)
        print("K-STEPS ABLATION STUDY - COMPREHENSIVE STATISTICS REPORT")
        print("=" * 80)
        print(f"Dataset: CORA")
        print(f"Splits analyzed: {', '.join(self.data.keys()).upper()}")
        print(f"K-steps range: {min(self.steps)} - {max(self.steps)}")
        print("\n" + "=" * 80)

        metrics = ['test_f1', 'test_accuracy', 'val_f1', 'val_loss', 'duration']

        for split in self.data.keys():
            print(f"\n{split.upper()} SPLIT ANALYSIS:")
            print("-" * 40)

            split_data = self.df[self.df['split'] == split]

            for metric in metrics:
                values = split_data[metric].values
                best_idx = np.argmax(values) if metric != 'val_loss' else np.argmin(values)
                best_value = values[best_idx]
                best_steps = split_data.iloc[best_idx]['steps']

                mean_val = np.mean(values)
                std_val = np.std(values)

                unit = "%" if metric in ['test_f1', 'test_accuracy', 'val_f1'] else (
                    "s" if metric == 'duration' else "")

                print(f"{metric.replace('_', ' ').title():<20}: "
                      f"Best = {best_value:.2f}{unit} (k={int(best_steps)}), "
                      f"Mean = {mean_val:.2f}{unit}, "
                      f"Std = {std_val:.2f}{unit}")

            # Find optimal k-steps (best test_f1 vs fastest)
            fastest_idx = np.argmin(split_data['duration'].values)
            fastest_steps = split_data.iloc[fastest_idx]['steps']
            fastest_duration = split_data.iloc[fastest_idx]['duration']

            best_f1_idx = np.argmax(split_data['test_f1'].values)
            best_f1_steps = split_data.iloc[best_f1_idx]['steps']
            best_f1_value = split_data.iloc[best_f1_idx]['test_f1']

            print(f"\nOptimal configurations for {split.upper()}:")
            print(f"  • Speed-optimized: k={int(fastest_steps)} ({fastest_duration:.1f}s)")
            print(f"  • Performance-optimized: k={int(best_f1_steps)} ({best_f1_value:.2f}% F1)")

        # Cross-split comparison
        print("\n" + "=" * 80)
        print("CROSS-SPLIT COMPARISON:")
        print("-" * 40)

        for metric in ['test_f1', 'test_accuracy', 'val_f1']:
            print(f"\n{metric.replace('_', ' ').title()} - Best performance by split:")
            for split in self.data.keys():
                split_data = self.df[self.df['split'] == split]
                best_val = split_data[metric].max()
                best_steps = split_data.loc[split_data[metric].idxmax(), 'steps']
                print(f"  • {split.upper():<10}: {best_val:.2f}% (k={int(best_steps)})")

        print("\n" + "=" * 80)

    def save_all_plots(self, output_dir='./vis/ablation_plots', formats=['png', 'pdf']):
        """
        Generate and save all visualization plots
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        print(f"Generating and saving plots to {output_dir}/")

        # 1. Performance vs Steps plots
        metrics = ['test_f1', 'test_accuracy', 'val_f1', 'val_loss', 'duration']

        for metric in metrics:
            print(f"  • Generating {metric} vs steps plot...")
            fig = self.plot_performance_vs_steps(metric=metric)
            for fmt in formats:
                plt.savefig(f"{output_dir}/{metric}_vs_steps.{fmt}",
                            dpi=300, bbox_inches='tight', facecolor='#111827')
            plt.close(fig)

        # 2. Performance vs Duration plots
        for metric in ['test_f1', 'test_accuracy', 'val_f1']:
            print(f"  • Generating {metric} vs duration plot...")
            fig = self.plot_performance_vs_duration(metric=metric)
            for fmt in formats:
                plt.savefig(f"{output_dir}/{metric}_vs_duration.{fmt}",
                            dpi=300, bbox_inches='tight', facecolor='#111827')
            plt.close(fig)

        # 3. Comprehensive analysis
        print(f"  • Generating comprehensive analysis...")
        fig = self.plot_comprehensive_analysis()
        for fmt in formats:
            plt.savefig(f"{output_dir}/comprehensive_analysis.{fmt}",
                        dpi=300, bbox_inches='tight', facecolor='#111827')
        plt.close(fig)

        # 4. Heatmaps
        for metric in ['test_f1', 'test_accuracy', 'val_f1']:
            print(f"  • Generating {metric} heatmap...")
            fig = self.plot_heatmap(metric=metric)
            for fmt in formats:
                plt.savefig(f"{output_dir}/{metric}_heatmap.{fmt}",
                            dpi=300, bbox_inches='tight', facecolor='#111827')
            plt.close(fig)

        print("All plots saved successfully!")


def main():
    """
    Main function to run the complete ablation study visualization
    """
    print("K-Steps Ablation Study Visualization Tool")
    print("=" * 50)

    # Initialize visualizer
    visualizer = KStepsAblationVisualizer()

    # Generate statistics report
    visualizer.generate_statistics_report()

    # Create individual plots
    print("\nGenerating individual plots...")

    # 1. Test F1 vs Steps
    visualizer.plot_performance_vs_steps(metric='test_f1')
    plt.show()

    # 2. Test F1 vs Duration (efficiency plot)
    visualizer.plot_performance_vs_duration(metric='test_f1')
    plt.show()

    # 3. Comprehensive analysis
    visualizer.plot_comprehensive_analysis()
    plt.show()

    # 4. Test F1 heatmap
    visualizer.plot_heatmap(metric='test_f1')
    plt.show()

    # Save all plots
    print("\nSaving all plots...")
    visualizer.save_all_plots()

    print("Analysis complete!")


if __name__ == "__main__":
    main()