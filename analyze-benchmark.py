#!/usr/bin/env python3
"""
llama.cpp KV Cache 优化结果分析脚本
解析基准测试结果并生成对比图表
"""

import re
import os
import sys
from pathlib import Path
from collections import defaultdict

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # 非交互式后端
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("警告: matplotlib 未安装，将跳过图表生成")


def parse_result_file(filepath):
    """解析单个测试结果文件"""
    data = {
        'tokens_per_sec': [],
        'load_time_ms': [],
        'prompt_eval_ms': [],
        'output_gen_ms': []
    }

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    # 提取 tokens/s
    tps_matches = re.findall(r'(\d+\.\d+)\s*tokens/s', content)
    for match in tps_matches:
        data['tokens_per_sec'].append(float(match))

    # 提取 load time
    load_matches = re.findall(r'load time\s*=\s*(\d+\.\d+)\s*ms', content)
    for match in load_matches:
        data['load_time_ms'].append(float(match))

    # 提取 prompt eval time
    prompt_matches = re.findall(r'prompt eval time\s*=\s*(\d+\.\d+)\s*ms\s*/\s*(\d+)\s*tokens', content)
    for match in prompt_matches:
        data['prompt_eval_ms'].append(float(match[0]))

    # 提取 output generation time
    output_matches = re.findall(r'eval time\s*=\s*(\d+\.\d+)\s*ms\s*/\s*(\d+)\s*tokens', content)
    for match in output_matches:
        data['output_gen_ms'].append(float(match[0]))

    return data


def calculate_metrics(data):
    """计算平均指标"""
    if not data['tokens_per_sec']:
        return None

    return {
        'avg_tps': sum(data['tokens_per_sec']) / len(data['tokens_per_sec']),
        'max_tps': max(data['tokens_per_sec']),
        'min_tps': min(data['tokens_per_sec']),
        'avg_load_ms': sum(data['load_time_ms']) / len(data['load_time_ms']) if data['load_time_ms'] else 0,
        'avg_prompt_ms': sum(data['prompt_eval_ms']) / len(data['prompt_eval_ms']) if data['prompt_eval_ms'] else 0,
        'avg_output_ms': sum(data['output_gen_ms']) / len(data['output_gen_ms']) if data['output_gen_ms'] else 0,
    }


def parse_all_results(result_dir):
    """解析所有测试结果"""
    results = {}

    for filename in os.listdir(result_dir):
        if not filename.endswith('.txt'):
            continue

        test_name = filename.replace('.txt', '')
        filepath = os.path.join(result_dir, filename)
        data = parse_result_file(filepath)
        metrics = calculate_metrics(data)

        if metrics:
            results[test_name] = metrics

    return results


def generate_comparison_report(results, output_dir):
    """生成对比报告"""
    report_file = os.path.join(output_dir, 'comparison_report.txt')

    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("llama.cpp KV Cache 优化性能对比报告\n")
        f.write("=" * 80 + "\n\n")

        # 按 tokens/s 排序
        sorted_results = sorted(results.items(), key=lambda x: x[1]['avg_tps'], reverse=True)

        f.write(f"{'测试名称':<40} | {'吞吐量':>10} | {'加速比':>8} | {'加载时间':>10}\n")
        f.write("-" * 80 + "\n")

        baseline_tps = None
        for name, metrics in sorted_results:
            if 'baseline' in name:
                baseline_tps = metrics['avg_tps']
                speedup = 1.0
            elif baseline_tps:
                speedup = metrics['avg_tps'] / baseline_tps
            else:
                speedup = 1.0

            f.write(f"{name:<40} | {metrics['avg_tps']:>9.2f} | {speedup:>7.2%} | {metrics['avg_load_ms']:>9.2f}\n")

        f.write("\n" + "=" * 80 + "\n")

        # 分项分析
        baseline = results.get('baseline')
        if baseline:
            f.write("\n## 单项优化效果分析\n\n")

            analyses = [
                ('A1: madvise', 'a1_madvise', '大页优化'),
                ('A1: mlock', 'a1_mlock', '内存锁定'),
                ('A1: madvise+mlock', 'a1_both', '大页+锁定'),
                ('A3: 预取', 'a3_prefetch', '预取优化'),
                ('A2: block 64', 'a2_block_64', '分块布局(64)'),
                ('A2: block 128', 'a2_block_128', '分块布局(128)'),
                ('A2: block 256', 'a2_block_256', '分块布局(256)'),
            ]

            for title, key, desc in analyses:
                if key in results:
                    r = results[key]
                    tps_improve = (r['avg_tps'] - baseline['avg_tps']) / baseline['avg_tps'] * 100
                    load_improve = (baseline['avg_load_ms'] - r['avg_load_ms']) / baseline['avg_load_ms'] * 100 if baseline['avg_load_ms'] > 0 else 0

                    f.write(f"{title} ({desc}):\n")
                    f.write(f"  吞吐量: {baseline['avg_tps']:.2f} -> {r['avg_tps']:.2f} tok/s ({tps_improve:+.2f}%)\n")
                    if load_improve != 0:
                        f.write(f"  加载时间: {baseline['avg_load_ms']:.2f} -> {r['avg_load_ms']:.2f} ms ({load_improve:+.2f}%)\n")
                    f.write("\n")

        # 组合优化分析
        f.write("\n## 组合优化效果分析\n\n")
        combo_tests = [
            ('madvise+prefetch', 'comb_madvise_prefetch'),
            ('除 mlock 外所有', 'comb_all_except_mlock'),
            ('完整组合', 'comb_all'),
        ]

        for title, key in combo_tests:
            if key in results and baseline:
                r = results[key]
                tps_improve = (r['avg_tps'] - baseline['avg_tps']) / baseline['avg_tps'] * 100
                f.write(f"{title}:\n")
                f.write(f"  吞吐量: {baseline['avg_tps']:.2f} -> {r['avg_tps']:.2f} tok/s ({tps_improve:+.2f}%)\n")
                f.write("\n")

    print(f"报告已保存到: {report_file}")
    return report_file


def generate_charts(results, output_dir):
    """生成对比图表"""
    if not HAS_MATPLOTLIB:
        print("跳过图表生成（matplotlib 未安装）")
        return

    # 按 tokens/s 排序
    sorted_results = sorted(results.items(), key=lambda x: x[1]['avg_tps'])

    names = [r[0] for r in sorted_results]
    tps_values = [r[1]['avg_tps'] for r in sorted_results]

    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False

    # 图1: 吞吐量对比柱状图
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(names, tps_values)

    # 标记 baseline
    for i, name in enumerate(names):
        if 'baseline' in name:
            bars[i].set_color('gray')

    ax.set_xlabel('Tokens per Second')
    ax.set_title('KV Cache Optimization: Throughput Comparison')
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'throughput_comparison.png'), dpi=150)
    plt.close()

    # 图2: 加速比对比
    baseline_tps = results.get('baseline', {}).get('avg_tps')
    if baseline_tps:
        speedups = [r[1]['avg_tps'] / baseline_tps for r in sorted_results]
        speedup_names = [f"{r[0]} ({r[1]['avg_tps'] / baseline_tps:.2%})" for r in sorted_results]

        fig, ax = plt.subplots(figsize=(12, 6))
        colors = ['green' if s > 1.05 else 'gray' if s >= 0.95 else 'red' for s in speedups]

        ax.barh(speedup_names, speedups, color=colors)
        ax.axvline(x=1.0, color='black', linestyle='--', linewidth=1, label='Baseline')
        ax.set_xlabel('Speedup Ratio')
        ax.set_title('KV Cache Optimization: Speedup Comparison')
        ax.legend()
        ax.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'speedup_comparison.png'), dpi=150)
        plt.close()

    print(f"图表已保存到: {output_dir}/")


def main():
    if len(sys.argv) < 2:
        print("用法: python3 analyze-benchmark.py <result_dir>")
        print("示例: python3 analyze-benchmark.py ./benchmark-results-20251230-120000")
        sys.exit(1)

    result_dir = sys.argv[1]

    if not os.path.isdir(result_dir):
        print(f"错误: 不是有效的目录: {result_dir}")
        sys.exit(1)

    print(f"分析结果目录: {result_dir}")

    # 解析结果
    results = parse_all_results(result_dir)

    if not results:
        print("错误: 未找到有效的测试结果")
        sys.exit(1)

    print(f"解析到 {len(results)} 个测试结果")

    # 生成报告
    generate_comparison_report(results, result_dir)

    # 生成图表
    generate_charts(results, result_dir)

    print("\n分析完成！")


if __name__ == '__main__':
    main()
