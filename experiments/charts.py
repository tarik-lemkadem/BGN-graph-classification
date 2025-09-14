import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import warnings

warnings.filterwarnings('ignore')

# Set style for publication-quality plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams.update({
    'figure.figsize': (12, 8),
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'font.family': 'serif',
    'text.usetex': False  # Set to True if you have LaTeX installed
})


class GNNVisualization:
    def __init__(self):
        # Data from the table
        self.data = {
            'Method': ['GCN', 'GAT', 'SGC', 'APPNP', 'GCNII', 'JKNet', 'DAGNN', 'N-GCN', 'SIGN', 'Deep GWC',
                       'GBN (ours)'],
            'Cora_Public': [80.7, 83.4, 81.8, 84.6, 84.6, 80.0, 85.0, 82.0, 81.5, 86.4, 81.3],
            'Cora_Random': [81.2, 81.5, 81.0, 83.3, 85.5, np.nan, np.nan, np.nan, np.nan, np.nan, 88.0],
            'Cora_Geom': [73.3, 73.8, np.nan, 75.8, np.nan, 75.5, np.nan, np.nan, np.nan, np.nan, 85.8],
            'CiteSeer_Public': [71.0, 70.0, 70.8, 71.9, 72.4, 70.0, 72.5, 71.5, 70.5, 75.0, 64.8],
            'CiteSeer_Random': [71.1, 71.0, 71.4, 71.8, 73.4, np.nan, np.nan, np.nan, np.nan, np.nan, 75.6],
            'CiteSeer_Geom': [66.7, 67.3, np.nan, 68.4, np.nan, 67.9, np.nan, np.nan, np.nan, np.nan, 75.5],
            'PubMed_Public': [79.4, 77.2, 78.2, 80.3, 79.8, 81.0, 80.8, 80.0, 72.0, 81.6, 77.5],
            'PubMed_Random': [80.6, 79.6, 78.9, 80.1, 80.3, np.nan, np.nan, np.nan, np.nan, np.nan, 85.6],
            'PubMed_Geom': [77.4, 77.7, np.nan, 78.5, np.nan, 78.2, np.nan, np.nan, np.nan, np.nan, 86.4]
        }

        self.df = pd.DataFrame(self.data)
        self.df = self.df.set_index('Method')

        # Standard errors (from the table where available)
        self.std_errors = {
            'GBN (ours)': {
                'Cora_Random': 2.0, 'Cora_Geom': 1.1,
                'CiteSeer_Random': 1.3, 'CiteSeer_Geom': 0.8,
                'PubMed_Random': 0.6, 'PubMed_Geom': 0.3
            }
        }

        # Define colors for consistency
        self.colors = {
            'Cora': ['#2E86AB', '#A23B72', '#F18F01'],  # Blue shades
            'CiteSeer': ['#C73E1D', '#F4A261', '#E76F51'],  # Red/orange shades
            'PubMed': ['#06D6A0', '#118AB2', '#073B4C']  # Green/teal shades
        }

    def create_comprehensive_comparison(self):
        """Create a comprehensive comparison figure with multiple subplots"""
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # 1. Overall performance heatmap
        ax1 = fig.add_subplot(gs[0, :])
        self._plot_heatmap(ax1)

        # 2. Method ranking by dataset
        ax2 = fig.add_subplot(gs[1, 0])
        self._plot_method_ranking(ax2)

        # 3. Split sensitivity analysis
        ax3 = fig.add_subplot(gs[1, 1])
        self._plot_split_sensitivity(ax3)

        # 4. Performance distribution
        ax4 = fig.add_subplot(gs[1, 2])
        self._plot_performance_distribution(ax4)

        # 5. GBN vs SOTA comparison
        ax5 = fig.add_subplot(gs[2, :2])
        self._plot_gbn_vs_sota(ax5)

        # 6. Statistical significance
        ax6 = fig.add_subplot(gs[2, 2])
        self._plot_statistical_overview(ax6)

        plt.suptitle('GNN Performance Analysis: Comprehensive Overview', fontsize=18, y=0.98)
        plt.tight_layout()
        return fig

    def _plot_heatmap(self, ax):
        """Performance heatmap across all methods and datasets"""
        # Prepare data for heatmap
        heatmap_data = self.df.T

        # Create mask for NaN values
        mask = heatmap_data.isnull()

        # Create heatmap
        im = sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='RdYlGn',
                         center=75, ax=ax, mask=mask, cbar_kws={'label': 'Accuracy (%)'})

        ax.set_title('Performance Heatmap Across All Methods and Datasets')
        ax.set_xlabel('GNN Methods')
        ax.set_ylabel('Dataset-Split Combinations')

        # Highlight GBN row
        for i in range(len(heatmap_data.columns)):
            if 'GBN' in heatmap_data.columns[i]:
                ax.add_patch(Rectangle((i, 0), 1, len(heatmap_data),
                                       fill=False, edgecolor='red', lw=3))

    def _plot_method_ranking(self, ax):
        """Show method ranking by average performance"""
        # Calculate average performance (excluding NaN)
        avg_performance = self.df.mean(axis=1, skipna=True).sort_values(ascending=True)

        colors = ['red' if 'GBN' in method else 'steelblue' for method in avg_performance.index]

        bars = ax.barh(range(len(avg_performance)), avg_performance.values, color=colors, alpha=0.7)
        ax.set_yticks(range(len(avg_performance)))
        ax.set_yticklabels(avg_performance.index)
        ax.set_xlabel('Average Accuracy (%)')
        ax.set_title('Method Ranking\n(Average Performance)')

        # Add value labels
        for i, (method, value) in enumerate(avg_performance.items()):
            ax.text(value + 0.2, i, f'{value:.1f}', va='center', fontweight='bold')

        ax.grid(True, alpha=0.3)

    def _plot_split_sensitivity(self, ax):
        """Analyze sensitivity to different split types"""
        # Extract split types
        splits = ['Public', 'Random', 'Geom']
        datasets = ['Cora', 'CiteSeer', 'PubMed']

        split_performance = {}
        for split in splits:
            split_cols = [col for col in self.df.columns if split in col]
            split_performance[split] = self.df[split_cols].mean(axis=1, skipna=True)

        split_df = pd.DataFrame(split_performance)

        # Plot violin plot
        data_for_violin = []
        labels = []
        for split in splits:
            valid_data = split_df[split].dropna()
            data_for_violin.append(valid_data.values)
            labels.append(f'{split}\n(n={len(valid_data)})')

        violin_parts = ax.violinplot(data_for_violin, positions=range(len(splits)), showmeans=True)
        ax.set_xticks(range(len(splits)))
        ax.set_xticklabels(labels)
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Split Type Sensitivity\n(Performance Distribution)')
        ax.grid(True, alpha=0.3)

        # Color the violins
        colors = ['lightblue', 'lightgreen', 'lightsalmon']
        for pc, color in zip(violin_parts['bodies'], colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)

    def _plot_performance_distribution(self, ax):
        """Show performance distribution across datasets"""
        datasets = ['Cora', 'CiteSeer', 'PubMed']
        dataset_performance = {}

        for dataset in datasets:
            dataset_cols = [col for col in self.df.columns if dataset in col]
            all_values = self.df[dataset_cols].values.flatten()
            all_values = all_values[~np.isnan(all_values)]
            dataset_performance[dataset] = all_values

        # Create box plot
        box_data = [dataset_performance[dataset] for dataset in datasets]
        bp = ax.boxplot(box_data, labels=datasets, patch_artist=True)

        # Color the boxes
        colors = ['lightblue', 'lightcoral', 'lightgreen']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Performance Distribution\nby Dataset')
        ax.grid(True, alpha=0.3)

    def _plot_gbn_vs_sota(self, ax):
        """Compare GBN with current SOTA methods"""
        # Define SOTA for each dataset-split combination
        sota_methods = {}
        gbn_performance = {}

        for col in self.df.columns:
            # Find SOTA (excluding GBN for fair comparison)
            other_methods = self.df[self.df.index != 'GBN (ours)'][col].dropna()
            if len(other_methods) > 0:
                sota_value = other_methods.max()
                sota_method = other_methods.idxmax()
                sota_methods[col] = (sota_value, sota_method)

                # Get GBN performance
                gbn_val = self.df.loc['GBN (ours)', col]
                if not np.isnan(gbn_val):
                    gbn_performance[col] = gbn_val

        # Prepare data for plotting
        categories = list(gbn_performance.keys())
        sota_values = [sota_methods[cat][0] for cat in categories]
        gbn_values = [gbn_performance[cat] for cat in categories]

        x = np.arange(len(categories))
        width = 0.35

        bars1 = ax.bar(x - width / 2, sota_values, width, label='Previous SOTA', alpha=0.7, color='lightcoral')
        bars2 = ax.bar(x + width / 2, gbn_values, width, label='GBN (Ours)', alpha=0.7, color='steelblue')

        ax.set_xlabel('Dataset-Split Combinations')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('GBN vs Previous State-of-the-Art')
        ax.set_xticks(x)
        ax.set_xticklabels([cat.replace('_', '\n') for cat in categories], rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Add value labels and improvement indicators
        for i, (sota_val, gbn_val) in enumerate(zip(sota_values, gbn_values)):
            improvement = gbn_val - sota_val
            color = 'green' if improvement > 0 else 'red'
            ax.annotate(f'+{improvement:.1f}' if improvement > 0 else f'{improvement:.1f}',
                        xy=(i + width / 2, gbn_val + 0.5), ha='center', va='bottom',
                        color=color, fontweight='bold', fontsize=9)

    def _plot_statistical_overview(self, ax):
        """Statistical overview and summary"""
        # Calculate key statistics
        stats_text = []

        # GBN SOTA achievements
        gbn_wins = 0
        total_comparisons = 0

        for col in self.df.columns:
            if not np.isnan(self.df.loc['GBN (ours)', col]):
                other_methods = self.df[self.df.index != 'GBN (ours)'][col].dropna()
                if len(other_methods) > 0:
                    total_comparisons += 1
                    if self.df.loc['GBN (ours)', col] > other_methods.max():
                        gbn_wins += 1

        win_rate = (gbn_wins / total_comparisons) * 100 if total_comparisons > 0 else 0

        stats_text.append(f"GBN Achievements:")
        stats_text.append(f"• SOTA in {gbn_wins}/{total_comparisons} comparisons ({win_rate:.1f}%)")

        # Best improvements
        improvements = []
        for col in self.df.columns:
            gbn_val = self.df.loc['GBN (ours)', col]
            if not np.isnan(gbn_val):
                other_methods = self.df[self.df.index != 'GBN (ours)'][col].dropna()
                if len(other_methods) > 0:
                    best_other = other_methods.max()
                    improvement = gbn_val - best_other
                    improvements.append((col, improvement))

        # Sort by improvement
        improvements.sort(key=lambda x: x[1], reverse=True)

        stats_text.append(f"\nTop Improvements:")
        for col, imp in improvements[:3]:
            stats_text.append(f"• {col.replace('_', ' ')}: +{imp:.1f}%")

        # Dataset-wise analysis
        datasets = ['Cora', 'CiteSeer', 'PubMed']
        stats_text.append(f"\nDataset Analysis:")
        for dataset in datasets:
            dataset_cols = [col for col in self.df.columns if dataset in col]
            gbn_scores = [self.df.loc['GBN (ours)', col] for col in dataset_cols if
                          not np.isnan(self.df.loc['GBN (ours)', col])]
            if gbn_scores:
                avg_score = np.mean(gbn_scores)
                stats_text.append(f"• {dataset}: {avg_score:.1f}% avg")

        # Display text
        ax.text(0.05, 0.95, '\n'.join(stats_text), transform=ax.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        ax.set_title('Statistical Summary')

    def create_dataset_specific_plots(self):
        """Create individual plots for each dataset"""
        datasets = ['Cora', 'CiteSeer', 'PubMed']
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        for i, dataset in enumerate(datasets):
            ax = axes[i]
            dataset_cols = [col for col in self.df.columns if dataset in col]
            dataset_data = self.df[dataset_cols].dropna(how='all')

            # Create grouped bar chart
            splits = ['Public', 'Random', 'Geom']
            x = np.arange(len(dataset_data.index))
            width = 0.25

            for j, split in enumerate(splits):
                split_col = f'{dataset}_{split}'
                if split_col in dataset_data.columns:
                    values = dataset_data[split_col].fillna(0)
                    mask = dataset_data[split_col].notna()
                    bars = ax.bar(x[mask] + j * width, values[mask], width,
                                  label=split, alpha=0.8, color=self.colors[dataset][j])

                    # Add error bars for GBN
                    if 'GBN (ours)' in dataset_data.index and split_col in self.std_errors.get('GBN (ours)', {}):
                        gbn_idx = list(dataset_data.index).index('GBN (ours)')
                        if mask.iloc[gbn_idx]:
                            std_err = self.std_errors['GBN (ours)'][split_col]
                            ax.errorbar(gbn_idx + j * width, values.iloc[gbn_idx],
                                        yerr=std_err, fmt='none', color='black', capsize=3)

            ax.set_xlabel('Methods')
            ax.set_ylabel('Accuracy (%)')
            ax.set_title(f'{dataset} Dataset Performance')
            ax.set_xticks(x + width)
            ax.set_xticklabels(dataset_data.index, rotation=45, ha='right')
            ax.legend()
            ax.grid(True, alpha=0.3)

            # Highlight GBN bars
            if 'GBN (ours)' in dataset_data.index:
                gbn_idx = list(dataset_data.index).index('GBN (ours)')
                ax.axvline(x=gbn_idx + width, color='red', linestyle='--', alpha=0.7, linewidth=2)

        plt.tight_layout()
        return fig

    def create_publication_summary_figure(self):
        """Create a clean summary figure suitable for paper"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))

        # 1. Performance comparison across splits
        methods_to_show = ['GCN', 'GAT', 'APPNP', 'GCNII', 'Deep GWC', 'GBN (ours)']
        splits = ['Public', 'Random', 'Geom']

        # Calculate average across datasets for each split
        split_averages = {}
        for method in methods_to_show:
            split_averages[method] = {}
            for split in splits:
                split_cols = [col for col in self.df.columns if split in col]
                if method in self.df.index:
                    values = self.df.loc[method, split_cols].dropna()
                    if len(values) > 0:
                        split_averages[method][split] = values.mean()
                    else:
                        split_averages[method][split] = np.nan

        # Plot grouped bar chart
        x = np.arange(len(methods_to_show))
        width = 0.25

        for i, split in enumerate(splits):
            values = [split_averages[method][split] for method in methods_to_show]
            mask = ~np.isnan(values)
            colors = ['red' if 'GBN' in method else 'steelblue' for method in methods_to_show]
            split_colors = ['lightcoral', 'lightgreen', 'lightsalmon'][i]

            ax1.bar(x[mask] + i * width, np.array(values)[mask], width,
                    label=split, alpha=0.8, color=split_colors)

        ax1.set_xlabel('Methods')
        ax1.set_ylabel('Average Accuracy (%)')
        ax1.set_title('Average Performance Across Split Types')
        ax1.set_xticks(x + width)
        ax1.set_xticklabels(methods_to_show, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. GBN improvement over SOTA
        datasets = ['Cora', 'CiteSeer', 'PubMed']
        improvements = []
        categories = []

        for dataset in datasets:
            for split in ['Random', 'Geom']:  # Focus on splits where GBN excels
                col = f'{dataset}_{split}'
                if col in self.df.columns:
                    gbn_val = self.df.loc['GBN (ours)', col]
                    if not np.isnan(gbn_val):
                        other_vals = self.df[self.df.index != 'GBN (ours)'][col].dropna()
                        if len(other_vals) > 0:
                            best_other = other_vals.max()
                            improvement = gbn_val - best_other
                            improvements.append(improvement)
                            categories.append(f'{dataset}\n{split}')

        colors = ['green' if imp > 0 else 'red' for imp in improvements]
        bars = ax2.bar(range(len(improvements)), improvements, color=colors, alpha=0.7)
        ax2.set_xlabel('Dataset-Split Combinations')
        ax2.set_ylabel('Improvement over Previous SOTA (%)')
        ax2.set_title('GBN Performance Improvements')
        ax2.set_xticks(range(len(categories)))
        ax2.set_xticklabels(categories)
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax2.grid(True, alpha=0.3)

        # Add value labels
        for i, (bar, imp) in enumerate(zip(bars, improvements)):
            height = bar.get_height()
            ax2.annotate(f'{imp:+.1f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                         xytext=(0, 3 if height >= 0 else -15), textcoords="offset points",
                         ha='center', va='bottom' if height >= 0 else 'top', fontweight='bold')

        # 3. Dataset-wise performance radar
        datasets = ['Cora', 'CiteSeer', 'PubMed']
        methods_radar = ['GCN', 'GAT', 'APPNP', 'Deep GWC', 'GBN (ours)']

        # Calculate average performance per dataset
        angles = np.linspace(0, 2 * np.pi, len(datasets), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle

        ax3 = plt.subplot(2, 2, 3, projection='polar')

        for method in methods_radar:
            values = []
            for dataset in datasets:
                dataset_cols = [col for col in self.df.columns if dataset in col]
                method_vals = self.df.loc[method, dataset_cols].dropna()
                if len(method_vals) > 0:
                    values.append(method_vals.mean())
                else:
                    values.append(0)

            values += values[:1]  # Complete the circle

            color = 'red' if 'GBN' in method else None
            linewidth = 3 if 'GBN' in method else 1
            ax3.plot(angles, values, 'o-', linewidth=linewidth, label=method, color=color)
            if 'GBN' in method:
                ax3.fill(angles, values, alpha=0.25, color='red')

        ax3.set_xticks(angles[:-1])
        ax3.set_xticklabels(datasets)
        ax3.set_ylim(0, 90)
        ax3.set_title('Performance Profile Across Datasets', y=1.08)
        ax3.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))

        # 4. Statistical significance and coverage
        coverage_data = []
        methods_coverage = ['GCN', 'GAT', 'SGC', 'APPNP', 'GCNII', 'Deep GWC', 'GBN (ours)']

        for method in methods_coverage:
            total_experiments = len(self.df.columns)
            reported_experiments = self.df.loc[method].notna().sum()
            coverage = (reported_experiments / total_experiments) * 100

            # Average performance where reported
            avg_performance = self.df.loc[method].mean(skipna=True)

            coverage_data.append({
                'Method': method,
                'Coverage': coverage,
                'Avg_Performance': avg_performance,
                'Is_GBN': 'GBN' in method
            })

        coverage_df = pd.DataFrame(coverage_data)

        # Scatter plot: Coverage vs Performance
        colors = ['red' if is_gbn else 'steelblue' for is_gbn in coverage_df['Is_GBN']]
        sizes = [100 if is_gbn else 50 for is_gbn in coverage_df['Is_GBN']]

        scatter = ax4.scatter(coverage_df['Coverage'], coverage_df['Avg_Performance'],
                              c=colors, s=sizes, alpha=0.7, edgecolors='black')

        # Add method labels
        for i, row in coverage_df.iterrows():
            ax4.annotate(row['Method'], (row['Coverage'], row['Avg_Performance']),
                         xytext=(5, 5), textcoords='offset points', fontsize=9)

        ax4.set_xlabel('Experimental Coverage (%)')
        ax4.set_ylabel('Average Performance (%)')
        ax4.set_title('Method Coverage vs Performance')
        ax4.grid(True, alpha=0.3)

        plt.suptitle('GBN: Graph Batch Normalization - Performance Analysis', fontsize=16, y=0.98)
        plt.tight_layout()
        return fig

    def save_all_figures(self, output_dir='./vis/figures/'):
        """Save all figures in high quality"""
        import os
        os.makedirs(output_dir, exist_ok=True)

        # Comprehensive overview
        fig1 = self.create_comprehensive_comparison()
        fig1.savefig(f'{output_dir}gnn_comprehensive_analysis.png', dpi=300, bbox_inches='tight')
        fig1.savefig(f'{output_dir}gnn_comprehensive_analysis.pdf', bbox_inches='tight')

        # Dataset-specific plots
        fig2 = self.create_dataset_specific_plots()
        fig2.savefig(f'{output_dir}gnn_dataset_specific.png', dpi=300, bbox_inches='tight')
        fig2.savefig(f'{output_dir}gnn_dataset_specific.pdf', bbox_inches='tight')

        # Publication summary
        fig3 = self.create_publication_summary_figure()
        fig3.savefig(f'{output_dir}gnn_publication_summary.png', dpi=300, bbox_inches='tight')
        fig3.savefig(f'{output_dir}gnn_publication_summary.pdf', bbox_inches='tight')

        print(f"All figures saved to {output_dir}")
        return [fig1, fig2, fig3]


# Usage example
if __name__ == "__main__":
    # Create visualization instance
    viz = GNNVisualization()

    # Generate and save all figures
    figures = viz.save_all_figures()

    # Display the publication summary (most important for paper)
    plt.show()

    # Print summary statistics
    print("\n" + "=" * 60)
    print("GBN PERFORMANCE SUMMARY")
    print("=" * 60)

    df = viz.df
    gbn_row = df.loc['GBN (ours)']

    print(f"GBN reported results: {gbn_row.notna().sum()}/{len(df.columns)} experiments")
    print(f"Average performance: {gbn_row.mean(skipna=True):.1f}%")

    # Count SOTA achievements
    sota_count = 0
    total_comparisons = 0

    for col in df.columns:
        if not np.isnan(gbn_row[col]):
            other_methods = df[df.index != 'GBN (ours)'][col].dropna()
            if len(other_methods) > 0:
                total_comparisons += 1
                if gbn_row[col] > other_methods.max():
                    sota_count += 1
                    print(f"SOTA in {col}: {gbn_row[col]:.1f}% vs {other_methods.max():.1f}%")

    print(f"\nSOTA achievements: {sota_count}/{total_comparisons} ({(sota_count / total_comparisons) * 100:.1f}%)")
    print("=" * 60)


if __name__ == "__main__":
    # Create visualization instance
    viz = GNNVisualization()

    # Generate and save all figures
    figures = viz.save_all_figures()

    # Display the publication summary (most important for paper)
    plt.show()

    # Print summary statistics
    print("\n" + "=" * 60)
    print("GBN PERFORMANCE SUMMARY")
    print("=" * 60)

    df = viz.df
    gbn_row = df.loc['GBN (ours)']

    print(f"GBN reported results: {gbn_row.notna().sum()}/{len(df.columns)} experiments")
    print(f"Average performance: {gbn_row.mean(skipna=True):.1f}%")

    # Count SOTA achievements
    sota_count = 0
    total_comparisons = 0

    for col in df.columns:
        if not np.isnan(gbn_row[col]):
            other_methods = df[df.index != 'GBN (ours)'][col].dropna()
            if len(other_methods) > 0:
                total_comparisons += 1
                if gbn_row[col] > other_methods.max():
                    sota_count += 1
                    print(f"SOTA in {col}: {gbn_row[col]:.1f}% vs {other_methods.max():.1f}%")

    print(f"\nSOTA achievements: {sota_count}/{total_comparisons} ({(sota_count / total_comparisons) * 100:.1f}%)")
    print("=" * 60)