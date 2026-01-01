#!/usr/bin/env python3
"""
llama.cpp KV Cache Optimization Benchmark Analysis Script

Analyzes benchmark results from benchmark-kv-opts.sh and generates:
- CSV export
- Statistical summary (mean, std dev, min, max)
- Performance improvement calculations
- Optional visualization plots
"""

import argparse
import json
import csv
import os
import sys
from pathlib import Path
from typing import Dict, List, Any
from statistics import mean, stdev
from collections import defaultdict


def load_results(directory: str) -> List[Dict[str, Any]]:
    """Load all JSON result files from directory."""
    results = []
    path = Path(directory)
    for json_file in sorted(path.glob("*.json")):
        with open(json_file, 'r') as f:
            try:
                data = json.load(f)
                if isinstance(data, list):
                    results.extend(data)
                else:
                    results.append(data)
            except json.JSONDecodeError as e:
                print(f"Warning: Could not parse {json_file}: {e}", file=sys.stderr)
    return results


def group_by_config(results: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group results by configuration name."""
    grouped = defaultdict(list)
    for r in results:
        config = r.get('config', 'unknown')
        grouped[config].append(r)
    return grouped


def calculate_stats(values: List[float]) -> Dict[str, float]:
    """Calculate statistics for a list of values."""
    if not values:
        return {'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'count': 0}
    return {
        'mean': mean(values),
        'std': stdev(values) if len(values) > 1 else 0,
        'min': min(values),
        'max': max(values),
        'count': len(values)
    }


def compare_to_baseline(grouped: Dict[str, List[Dict[str, Any]]],
                        metric: str = 't_tokens_per_second') -> Dict[str, Dict[str, float]]:
    """Calculate improvement relative to baseline."""
    if 'baseline' not in grouped:
        return {}

    baseline_values = [r.get(metric, 0) for r in grouped['baseline'] if r.get(metric, 0) > 0]
    if not baseline_values:
        return {}

    baseline_mean = mean(baseline_values)

    improvements = {}
    for config, runs in grouped.items():
        if config == 'baseline':
            improvements[config] = {'ratio': 1.0, 'improvement_percent': 0.0}
            continue

        values = [r.get(metric, 0) for r in runs if r.get(metric, 0) > 0]
        if values:
            config_mean = mean(values)
            improvements[config] = {
                'ratio': config_mean / baseline_mean,
                'improvement_percent': ((config_mean / baseline_mean) - 1.0) * 100
            }

    return improvements


def print_summary(grouped: Dict[str, List[Dict[str, Any]]],
                  improvements: Dict[str, Dict[str, float]]):
    """Print summary table."""
    print("\n" + "=" * 100)
    print("KV CACHE OPTIMIZATION BENCHMARK SUMMARY")
    print("=" * 100)

    # Define config order
    config_order = ['baseline', 'madvise', 'prefetch', 'block64', 'block128', 'block256', 'full']

    print(f"\n{'Config':<15} | {'t/s (mean)':<12} | {'t/s (std)':<12} | {'Speedup':<10} | {'Improvement':<12}")
    print("-" * 100)

    for config in config_order:
        if config not in grouped:
            continue
        runs = grouped[config]
        tps_values = [r.get('t_tokens_per_second', 0) for r in runs if r.get('t_tokens_per_second', 0) > 0]
        if not tps_values:
            continue

        stats = calculate_stats(tps_values)
        improvement = improvements.get(config, {})

        speedup = improvement.get('ratio', 0)
        imp_pct = improvement.get('improvement_percent', 0)

        print(f"{config:<15} | {stats['mean']:>10.2f} | {stats['std']:>10.2f} | "
              f"{speedup:>8.2f}x | {imp_pct:>+10.1f}%")

    print("=" * 100)


def print_detailed_stats(grouped: Dict[str, List[Dict[str, Any]]]):
    """Print detailed statistics for each configuration."""
    print("\n" + "=" * 120)
    print("DETAILED STATISTICS")
    print("=" * 120)

    metrics = [
        ('t_prompt_processing_ms', 'Prompt Processing (ms)', 'lower'),
        ('t_tokens_per_second', 'Tokens/Second', 'higher'),
        ('t_total_ms', 'Total Time (ms)', 'lower'),
    ]

    for config, runs in sorted(grouped.items()):
        print(f"\n--- {config.upper()} (n={len(runs)}) ---")

        for key, label, preference in metrics:
            values = [r.get(key, 0) for r in runs if r.get(key, 0) > 0]
            if not values:
                continue

            stats = calculate_stats(values)
            direction_arrow = "↑" if preference == "higher" else "↓"

            print(f"  {label:<25}: mean={stats['mean']:>8.2f}, "
                  f"std={stats['std']:>8.2f}, min={stats['min']:>8.2f}, max={stats['max']:>8.2f} {direction_arrow}")


def export_csv(grouped: Dict[str, List[Dict[str, Any]]],
               improvements: Dict[str, Dict[str, float]],
               output_path: str):
    """Export results to CSV file."""
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)

        # Summary CSV
        writer.writerow(['config', 't/s_mean', 't/s_std', 't/s_min', 't/s_max', 'n_runs',
                        'speedup_ratio', 'improvement_percent'])

        config_order = ['baseline', 'madvise', 'prefetch', 'block64', 'block128', 'block256', 'full']

        for config in config_order:
            if config not in grouped:
                continue
            runs = grouped[config]
            tps_values = [r.get('t_tokens_per_second', 0) for r in runs if r.get('t_tokens_per_second', 0) > 0]
            if not tps_values:
                continue

            stats = calculate_stats(tps_values)
            improvement = improvements.get(config, {})

            writer.writerow([
                config,
                f"{stats['mean']:.4f}",
                f"{stats['std']:.4f}",
                f"{stats['min']:.4f}",
                f"{stats['max']:.4f}",
                stats['count'],
                f"{improvement.get('ratio', 0):.4f}",
                f"{improvement.get('improvement_percent', 0):.2f}"
            ])

    print(f"\nCSV summary exported to: {output_path}")


def export_raw_csv(results: List[Dict[str, Any]], output_path: str):
    """Export raw results to CSV file."""
    if not results:
        return

    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=sorted(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"Raw data exported to: {output_path}")


def generate_plots(grouped: Dict[str, List[Dict[str, Any]]],
                   output_dir: str):
    """Generate visualization plots (requires matplotlib)."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("\nNote: matplotlib not available. Skipping plots.")
        print("Install with: pip install matplotlib numpy")
        return

    config_order = ['baseline', 'madvise', 'prefetch', 'block64', 'block128', 'block256', 'full']

    # Prepare data
    configs = []
    means = []
    stds = []

    for config in config_order:
        if config not in grouped:
            continue
        runs = grouped[config]
        tps_values = [r.get('t_tokens_per_second', 0) for r in runs if r.get('t_tokens_per_second', 0) > 0]
        if tps_values:
            configs.append(config)
            means.append(mean(tps_values))
            stds.append(stdev(tps_values) if len(tps_values) > 1 else 0)

    if not configs:
        return

    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Bar plot with error bars
    x_pos = np.arange(len(configs))
    bars = ax1.bar(x_pos, means, yerr=stds, capsize=5, alpha=0.7,
                   color=['#333333', '#4477aa', '#66ccee', '#228833',
                          '#ccbb44', '#ee6677', '#aa3377'])
    ax1.set_xlabel('Configuration')
    ax1.set_ylabel('Tokens/Second')
    ax1.set_title('KV Cache Optimization Performance')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(configs, rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for i, (bar, m) in enumerate(zip(bars, means)):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(stds)*0.1,
                f'{m:.1f}', ha='center', va='bottom', fontsize=9)

    # Speedup plot (relative to baseline)
    if len(means) > 0:
        baseline = means[0] if configs[0] == 'baseline' else means[config_order.index('baseline')] if 'baseline' in configs else None
        if baseline:
            speedups = [m / baseline for m in means]
            bars2 = ax2.bar(x_pos, speedups, alpha=0.7,
                           color=['#333333', '#4477aa', '#66ccee', '#228833',
                                  '#ccbb44', '#ee6677', '#aa3377'])
            ax2.set_xlabel('Configuration')
            ax2.set_ylabel('Speedup (x)')
            ax2.set_title('Performance Improvement vs Baseline')
            ax2.set_xticks(x_pos)
            ax2.set_xticklabels(configs, rotation=45, ha='right')
            ax2.grid(axis='y', alpha=0.3)
            ax2.axhline(y=1.0, color='r', linestyle='--', alpha=0.5)

            # Add value labels
            for bar, s in zip(bars2, speedups):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                        f'{s:.2f}x', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()

    output_path = os.path.join(output_dir, 'benchmark_plots.png')
    plt.savefig(output_path, dpi=150)
    print(f"Plots saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Analyze llama.cpp KV cache optimization benchmark results'
    )
    parser.add_argument(
        'directory',
        help='Directory containing benchmark result JSON files'
    )
    parser.add_argument(
        '--csv',
        action='store_true',
        help='Export results to CSV'
    )
    parser.add_argument(
        '--raw-csv',
        action='store_true',
        help='Export raw results to CSV'
    )
    parser.add_argument(
        '--plots',
        action='store_true',
        help='Generate visualization plots (requires matplotlib)'
    )
    parser.add_argument(
        '--detailed',
        action='store_true',
        help='Show detailed statistics'
    )
    parser.add_argument(
        '--output-dir',
        default=None,
        help='Output directory for CSV and plots (default: input directory)'
    )

    args = parser.parse_args()

    # Load results
    results = load_results(args.directory)
    if not results:
        print(f"Error: No valid JSON results found in {args.directory}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(results)} result(s)")

    # Group by config
    grouped = group_by_config(results)

    # Calculate improvements
    improvements = compare_to_baseline(grouped)

    # Print summary
    print_summary(grouped, improvements)

    # Print detailed stats if requested
    if args.detailed:
        print_detailed_stats(grouped)

    # Export CSV if requested
    output_dir = args.output_dir if args.output_dir else args.directory

    if args.csv:
        csv_path = os.path.join(output_dir, 'benchmark_summary.csv')
        export_csv(grouped, improvements, csv_path)

    if args.raw_csv:
        raw_csv_path = os.path.join(output_dir, 'benchmark_raw.csv')
        export_raw_csv(results, raw_csv_path)

    # Generate plots if requested
    if args.plots:
        generate_plots(grouped, output_dir)

    print("\nAnalysis complete!")


if __name__ == '__main__':
    main()
