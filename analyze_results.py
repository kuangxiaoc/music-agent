"""
实验结果分析脚本

功能：
1. 读取实验结果目录
2. 生成分数对比图
3. 生成提升曲线
4. 生成规则检查统计
5. 输出可视化报告

用法：
    python analyze_results.py experiment_results/exp_20260414_123456
    python analyze_results.py --input experiment_results/exp_20260414_123456 --output analysis_report
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List
from datetime import datetime

# 尝试导入 matplotlib，如果不可用则跳过绘图
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # 非交互式后端
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("[Warning] matplotlib 不可用，将仅生成文本报告")


def load_results(input_dir: str) -> Dict:
    """加载实验结果"""
    summary_file = os.path.join(input_dir, "summary.json")
    if not os.path.exists(summary_file):
        raise FileNotFoundError(f"结果文件不存在: {summary_file}")

    with open(summary_file, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_text_report(summary: Dict, output_dir: str):
    """生成文本报告"""
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("实验结果分析报告")
    report_lines.append("=" * 80)
    report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")

    # 基本信息
    report_lines.append(f"总实验次数: {summary['total_experiments']}")
    report_lines.append(f"成功: {summary['success_count']} | 失败: {summary['error_count']}")
    report_lines.append(f"成功率: {summary['success_count'] / summary['total_experiments']:.1%}")
    report_lines.append("")

    # 按模式对比
    report_lines.append("-" * 80)
    report_lines.append("按协作模式对比")
    report_lines.append("-" * 80)

    for mode, stats in summary["per_mode"].items():
        report_lines.append(f"\n{mode.upper()}:")
        report_lines.append(f"  成功次数: {stats['count']} ({stats['success_rate']:.0%})")
        report_lines.append(f"  平均分数: {stats['avg_score']:.4f}")
        report_lines.append(f"  最高分数: {stats['max_score']:.4f}")
        report_lines.append(f"  最低分数: {stats['min_score']:.4f}")
        if stats["scores"]:
            report_lines.append(f"  分数分布: {[f'{s:.3f}' for s in sorted(stats['scores'])]}")

    # 按歌曲分析
    report_lines.append("")
    report_lines.append("-" * 80)
    report_lines.append("按歌曲分析")
    report_lines.append("-" * 80)

    for song_id, stats in summary["per_song"].items():
        report_lines.append(f"\n{song_id}:")
        report_lines.append(f"  最佳模式: {stats['best_mode']}")
        report_lines.append(f"  最佳分数: {stats['best_score']:.4f}")

    # 模式对比表格
    report_lines.append("")
    report_lines.append("-" * 80)
    report_lines.append("模式对比表格")
    report_lines.append("-" * 80)

    modes = list(summary["per_mode"].keys())
    if modes:
        # 表头
        header = f"{'指标':<20}" + "".join(f"{m:<20}" for m in modes)
        report_lines.append(header)
        report_lines.append("-" * len(header))

        # 数据行
        metrics = [
            ("成功次数", lambda m: f"{m['count']}/{len(summary['songs'])}"),
            ("平均分数", lambda m: f"{m['avg_score']:.4f}"),
            ("最高分数", lambda m: f"{m['max_score']:.4f}"),
            ("最低分数", lambda m: f"{m['min_score']:.4f}"),
        ]

        for metric_name, func in metrics:
            row = f"{metric_name:<20}" + "".join(f"{func(summary['per_mode'][m]):<20}" for m in modes)
            report_lines.append(row)

    # 错误分析
    report_lines.append("")
    report_lines.append("-" * 80)
    report_lines.append("错误分析")
    report_lines.append("-" * 80)

    errors = [r for r in summary["results"] if r.get("status") == "error"]
    if errors:
        for err in errors:
            report_lines.append(f"  {err['song_id']} + {err['mode']}: {err.get('error', 'Unknown')}")
    else:
        report_lines.append("  无错误")

    # 保存报告
    os.makedirs(output_dir, exist_ok=True)
    report_file = os.path.join(output_dir, "report.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"📄 文本报告已保存至: {report_file}")
    return "\n".join(report_lines)


def generate_plots(summary: Dict, output_dir: str):
    """生成分数对比图和提升曲线"""
    if not HAS_MATPLOTLIB:
        print("[Skip] matplotlib 不可用，跳过绘图")
        return

    os.makedirs(output_dir, exist_ok=True)

    # 图 1: 模式分数对比（箱线图）
    fig, ax = plt.subplots(figsize=(10, 6))

    modes = list(summary["per_mode"].keys())
    scores_by_mode = [summary["per_mode"][m]["scores"] for m in modes]

    # 过滤空列表
    valid_data = [(m, s) for m, s in zip(modes, scores_by_mode) if s]
    if valid_data:
        valid_modes, valid_scores = zip(*valid_data)
        ax.boxplot(valid_scores, labels=valid_modes)
        ax.set_ylabel("Score")
        ax.set_title("Score Distribution by Collaboration Mode")
        ax.grid(True, alpha=0.3)

        plot_file = os.path.join(output_dir, "score_comparison.png")
        plt.tight_layout()
        plt.savefig(plot_file, dpi=150)
        plt.close()
        print(f"📊 分数对比图已保存至: {plot_file}")

    # 图 2: 各歌曲最佳分数对比（柱状图）
    fig, ax = plt.subplots(figsize=(10, 6))

    songs = summary["songs"]
    best_scores = [summary["per_song"][s]["best_score"] for s in songs]
    best_modes = [summary["per_song"][s]["best_mode"] for s in songs]

    x = range(len(songs))
    bars = ax.bar(x, best_scores, color='skyblue', edgecolor='black')

    # 在柱子上标注最佳模式
    for i, (song, score, mode) in enumerate(zip(songs, best_scores, best_modes)):
        ax.text(i, score + 0.1, f"{mode}\n{score:.2f}", ha='center', va='bottom', fontsize=8)

    ax.set_xlabel("Song ID")
    ax.set_ylabel("Best Score")
    ax.set_title("Best Score per Song")
    ax.set_xticks(list(x))
    ax.set_xticklabels(songs, rotation=45)
    ax.grid(True, alpha=0.3, axis='y')

    plot_file = os.path.join(output_dir, "best_scores_per_song.png")
    plt.tight_layout()
    plt.savefig(plot_file, dpi=150)
    plt.close()
    print(f"📊 歌曲最佳分数图已保存至: {plot_file}")

    # 图 3: 成功率对比（柱状图）
    fig, ax = plt.subplots(figsize=(10, 6))

    success_rates = [summary["per_mode"][m]["success_rate"] for m in modes]
    bars = ax.bar(modes, success_rates, color=['#FF9999', '#66B2FF', '#99FF99', '#FFCC99'], edgecolor='black')

    for bar, rate in zip(bars, success_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{rate:.0%}", ha='center', va='bottom', fontweight='bold')

    ax.set_ylabel("Success Rate")
    ax.set_title("Success Rate by Collaboration Mode")
    ax.set_ylim(0, max(success_rates) * 1.2 if success_rates else 1.0)
    ax.grid(True, alpha=0.3, axis='y')

    plot_file = os.path.join(output_dir, "success_rate.png")
    plt.tight_layout()
    plt.savefig(plot_file, dpi=150)
    plt.close()
    print(f"📊 成功率对比图已保存至: {plot_file}")


def analyze_results(input_dir: str, output_dir: str = None):
    """
    分析实验结果

    Args:
        input_dir: 实验结果输入目录（包含 summary.json）
        output_dir: 分析报告输出目录
    """
    print("=" * 80)
    print("📊 开始分析实验结果")
    print("=" * 80)

    # 加载结果
    summary = load_results(input_dir)
    print(f"📂 已加载结果: {summary['total_experiments']} 次实验")

    # 设置输出目录
    if output_dir is None:
        output_dir = input_dir + "_analysis"

    # 生成文本报告
    print("\n📝 生成文本报告...")
    report = generate_text_report(summary, output_dir)

    # 生成图表
    print("\n📈 生成图表...")
    generate_plots(summary, output_dir)

    # 打印报告
    print("\n" + report)

    print("\n" + "=" * 80)
    print(f"✅ 分析完成！报告已保存至: {output_dir}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="实验结果分析脚本")
    parser.add_argument(
        "input_dir",
        type=str,
        help="实验结果输入目录（包含 summary.json）",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default=None,
        help="分析报告输出目录",
    )

    args = parser.parse_args()

    analyze_results(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
