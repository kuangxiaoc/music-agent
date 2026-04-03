"""
多智能体音乐工作室 - 主入口
"""

import os
import argparse

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.graph import MusicStudio


def main():
    """
    主入口函数
    """
    parser = argparse.ArgumentParser(
        description="多智能体音乐工作室 - Multi-Agent Collaborative Symbolic Music Composition"
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        default="为这段旋律写一个明快的流行风格伴奏",
        help="伴奏创作提示",
    )
    parser.add_argument(
        "--bars", "-b",
        type=int,
        default=8,
        help="小节数",
    )
    parser.add_argument(
        "--max-iterations", "-i",
        type=int,
        default=config.MAX_ITERATIONS,
        help="最大迭代次数",
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=config.SCORE_THRESHOLD,
        help="兼容旧流程保留，默认工作流不依赖该阈值",
    )
    parser.add_argument(
        "--melody-file",
        type=str,
        default="",
        help="现成旋律 MIDI 文件路径；不传则从 melody_example 随机选择",
    )
    parser.add_argument(
        "--start-bar",
        type=int,
        default=-1,
        help="旋律片段起始小节（从 0 开始）；不传则随机选择合法片段",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=config.DEFAULT_NUM_CANDIDATES,
        help="每轮生成的伴奏候选数",
    )
    
    args = parser.parse_args()
    
    # 创建工作室
    studio = MusicStudio(
        max_iterations=args.max_iterations,
        score_threshold=args.threshold,
    )
    
    # 执行创作
    result = studio.compose(
        prompt=args.prompt,
        bars=args.bars,
        melody_file=args.melody_file,
        start_bar=args.start_bar,
        num_candidates=args.num_candidates,
    )
    
    return result


if __name__ == "__main__":
    main()
