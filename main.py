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
        help="最大候选轮数",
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
    parser.add_argument(
        "--no-reflection",
        action="store_true",
        default=False,
        help="禁用反思节点（跳过 Reflection Agent）",
    )
    parser.add_argument(
        "--memory-mode",
        type=str,
        choices=["none", "run", "global"],
        default=config.MEMORY_MODE,
        help="知识库作用域: none=不使用, run=运行内记忆, global=全局持久化",
    )
    parser.add_argument(
        "--no-strategy",
        action="store_true",
        default=False,
        help="禁用多策略生成（所有候选使用相同 prompt）",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["single", "feedback", "full"],
        default="full",
        help="协作模式: single=单次生成(无反馈), feedback=评分反馈迭代, full=+Reflection反思学习",
    )

    args = parser.parse_args()

    # 将 CLI 参数写入 config，供全局使用
    if args.no_reflection:
        config.ENABLE_REFLECTION = False
    config.MEMORY_MODE = args.memory_mode
    if args.no_strategy:
        config.ENABLE_STRATEGY = False
    config.DEFAULT_NUM_CANDIDATES = args.num_candidates
    config.COLLABORATION_MODE = args.mode

    # 创建工作室
    studio = MusicStudio(
        max_iterations=args.max_iterations,
        mode=args.mode,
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
