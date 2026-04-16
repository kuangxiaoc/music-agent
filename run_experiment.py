"""
批量实验运行脚本

功能：
1. 从 POP909 子集随机选择 N 首旋律
2. 遍历指定的协作模式（solo / two-agent / three-agent / full）
3. 自动运行实验并记录结果
4. 生成统计摘要

用法：
    python run_experiment.py --num-songs 5 --modes full three-agent
    python run_experiment.py --num-songs 5 --modes all
"""

import os
import sys
import json
import random
import argparse
import time
from datetime import datetime
from pathlib import Path

# 确保项目路径正确
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.graph import MusicStudio


# POP909 数据集路径
POP909_DIR = "out/keep"


def get_available_songs():
    """获取可用的歌曲列表（包含 aligned_flute.mid 的目录）"""
    songs = []
    for d in os.listdir(POP909_DIR):
        song_dir = os.path.join(POP909_DIR, d)
        flute_path = os.path.join(song_dir, f"{d}_aligned_flute.mid")
        if os.path.isdir(song_dir) and os.path.exists(flute_path):
            songs.append(d)
    return sorted(songs)


def select_random_songs(num_songs: int, seed: int = None):
    """随机选择 N 首歌曲"""
    if seed is not None:
        random.seed(seed)
    available = get_available_songs()
    if num_songs > len(available):
        print(f"[Warning] 只有 {len(available)} 首可用歌曲，但请求了 {num_songs} 首")
        num_songs = len(available)
    selected = random.sample(available, num_songs)
    return selected


def run_single_experiment(
    song_id: str,
    mode: str,
    prompt: str = "为这段旋律写一个明快的流行风格伴奏",
    bars: int = 8,
    max_iterations: int = 5,
    num_candidates: int = 2,
    start_bar: int = -1,
):
    """
    运行单次实验

    Returns:
        dict: 实验结果
    """
    melody_file = os.path.join(POP909_DIR, song_id, f"{song_id}_aligned_flute.mid")

    if not os.path.exists(melody_file):
        return {
            "status": "error",
            "error": f"旋律文件不存在: {melody_file}",
            "song_id": song_id,
            "mode": mode,
        }

    print("\n" + "=" * 80)
    print(f"🎵 开始实验: Song={song_id}, Mode={mode}")
    print("=" * 80)

    try:
        studio = MusicStudio(
            max_iterations=max_iterations,
            mode=mode,
        )

        result = studio.compose(
            prompt=prompt,
            bars=bars,
            melody_file=melody_file,
            start_bar=start_bar,
            num_candidates=num_candidates,
        )

        # 提取关键结果
        global_best = result.get("global_best_result", {})
        return {
            "status": "success",
            "song_id": song_id,
            "mode": mode,
            "final_score": global_best.get("nn_score", float("-inf")),  # 使用原始 NN 分数
            "final_normalized_score": global_best.get("score", float("-inf")),  # 归一化分数（参考）
            "iteration_count": result.get("iteration_count", 0),
            "global_best_candidate_index": global_best.get("index", -1),
            "output_dir": result.get("output_dir", ""),
            "melody_midi_path": result.get("melody_midi_path", ""),
            "accompaniment_midi_path": global_best.get("midi_path", ""),
        }

    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "song_id": song_id,
            "mode": mode,
        }


def run_batch_experiment(
    num_songs: int = 5,
    modes: list = None,
    max_iterations: int = 5,
    num_candidates: int = 2,
    seed: int = 42,
    output_dir: str = "experiment_results",
):
    """
    运行批量实验

    Args:
        num_songs: 歌曲数量
        modes: 协作模式列表
        max_iterations: 最大迭代轮数
        num_candidates: 每轮候选数
        seed: 随机种子
        output_dir: 结果输出目录
    """
    if modes is None or "all" in modes:
        modes = ["single", "feedback", "full"]

    # 创建结果目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = os.path.join(output_dir, f"exp_{timestamp}")
    os.makedirs(result_dir, exist_ok=True)

    # 选择歌曲
    songs = select_random_songs(num_songs, seed)
    print(f"\n📋 选择 {len(songs)} 首歌曲: {songs}")
    print(f"🔬 实验模式: {modes}")
    print(f"📊 总实验次数: {len(songs) * len(modes)}")
    print(f"📁 结果目录: {result_dir}")

    # 记录所有结果
    all_results = []
    start_time = time.time()

    for song_id in songs:
        for mode in modes:
            result = run_single_experiment(
                song_id=song_id,
                mode=mode,
                max_iterations=max_iterations,
                num_candidates=num_candidates,
            )
            all_results.append(result)

            # 保存中间结果
            result_file = os.path.join(result_dir, f"result_{song_id}_{mode}.json")
            with open(result_file, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            elapsed = time.time() - start_time
            print(f"\n✅ 完成: {song_id} + {mode} | 耗时: {elapsed:.1f}s | 分数: {result.get('final_score', 'N/A')}")

    # 生成统计摘要
    summary = generate_summary(all_results, songs, modes)
    summary_file = os.path.join(result_dir, "summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 打印摘要
    print("\n" + "=" * 80)
    print("📊 实验统计摘要")
    print("=" * 80)
    print_summary(summary)

    total_elapsed = time.time() - start_time
    print(f"\n⏱️  总耗时: {total_elapsed:.1f}s")
    print(f"📁 结果保存至: {result_dir}")

    return summary


def generate_summary(results: list, songs: list, modes: list) -> dict:
    """生成统计摘要"""
    summary = {
        "total_experiments": len(results),
        "success_count": 0,
        "error_count": 0,
        "songs": songs,
        "modes": modes,
        "per_mode": {},
        "per_song": {},
        "results": [],
    }

    # 按模式统计
    for mode in modes:
        mode_results = [r for r in results if r.get("mode") == mode and r.get("status") == "success"]
        summary["per_mode"][mode] = {
            "count": len(mode_results),
            "success_rate": len(mode_results) / len(songs) if songs else 0,
            "avg_score": sum(r.get("final_score", 0) for r in mode_results) / len(mode_results) if mode_results else 0,
            "max_score": max((r.get("final_score", float("-inf")) for r in mode_results), default=float("-inf")),
            "min_score": min((r.get("final_score", float("inf")) for r in mode_results), default=float("inf")),
            "scores": [r.get("final_score") for r in mode_results if r.get("status") == "success"],
        }

    # 按歌曲统计
    for song_id in songs:
        song_results = [r for r in results if r.get("song_id") == song_id and r.get("status") == "success"]
        summary["per_song"][song_id] = {
            "success_count": len(song_results),
            "best_mode": max(song_results, key=lambda x: x.get("final_score", float("-inf"))).get("mode") if song_results else "N/A",
            "best_score": max((r.get("final_score", float("-inf")) for r in song_results), default=float("-inf")),
        }

    # 总体统计
    summary["success_count"] = sum(1 for r in results if r.get("status") == "success")
    summary["error_count"] = sum(1 for r in results if r.get("status") == "error")

    # 保留详细结果（去除可能的敏感信息）
    summary["results"] = results

    return summary


def print_summary(summary: dict):
    """打印统计摘要"""
    print(f"\n总实验次数: {summary['total_experiments']}")
    print(f"成功: {summary['success_count']} | 失败: {summary['error_count']}")

    print("\n--- 按模式统计 ---")
    for mode, stats in summary["per_mode"].items():
        print(f"\n{mode}:")
        print(f"  成功次数: {stats['count']} ({stats['success_rate']:.0%})")
        print(f"  平均分数: {stats['avg_score']:.4f}")
        print(f"  最高分数: {stats['max_score']:.4f}")
        print(f"  最低分数: {stats['min_score']:.4f}")
        if stats["scores"]:
            print(f"  分数列表: {[f'{s:.4f}' for s in stats['scores']]}")

    print("\n--- 按歌曲统计 ---")
    for song_id, stats in summary["per_song"].items():
        print(f"\n{song_id}:")
        print(f"  成功次数: {stats['success_count']}")
        print(f"  最佳模式: {stats['best_mode']}")
        print(f"  最佳分数: {stats['best_score']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="批量音乐创作实验脚本")
    parser.add_argument(
        "--num-songs", "-n",
        type=int,
        default=5,
        help="实验歌曲数量",
    )
    parser.add_argument(
        "--modes", "-m",
        nargs="+",
        default=["full"],
        choices=["single", "feedback", "full", "all"],
        help="实验协作模式",
    )
    parser.add_argument(
        "--max-iterations", "-i",
        type=int,
        default=5,
        help="最大迭代轮数",
    )
    parser.add_argument(
        "--num-candidates", "-c",
        type=int,
        default=2,
        help="每轮候选数",
    )
    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=42,
        help="随机种子",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="experiment_results",
        help="结果输出目录",
    )

    args = parser.parse_args()

    run_batch_experiment(
        num_songs=args.num_songs,
        modes=args.modes,
        max_iterations=args.max_iterations,
        num_candidates=args.num_candidates,
        seed=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
