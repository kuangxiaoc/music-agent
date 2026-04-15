"""
LangGraph 状态定义
定义多智能体音乐工作室的全局状态
"""

from typing import TypedDict, List, Dict, Any


class MusicStudioState(TypedDict):
    """
    多智能体音乐工作室的全局状态
    """

    # ========== 核心内容 ==========
    prompt: str  # 伴奏创作提示
    melody_dsl: str  # 旋律 DSL 文本
    acc_dsl: str  # 当前最佳伴奏 DSL 文本
    melody_midi_path: str  # 旋律 MIDI 文件路径
    acc_midi_path: str  # 伴奏 MIDI 文件路径
    melody_tempo: float  # 旋律的 tempo (BPM)

    # ========== 来源信息 ==========
    melody_source_file: str  # 旋律来源文件
    source_start_bar: int  # 旋律片段起始小节

    # ========== 当前轮次（临时，会被覆盖）==========
    candidate_results: List[Dict[str, Any]]  # 当前轮候选评分结果

    # ========== 最佳结果（持久）==========
    global_best_result: Dict[str, Any]  # 历史全局最佳候选（包含 score 等）

    # ========== 偏好学习 ==========
    scorer_preferences: str  # 从评分差异中学到的评分器偏好
    contrast_insight: str  # 高分与低分候选的关键差异洞察

    # ========== 流程控制 ==========
    iteration_count: int  # 当前迭代次数
    stagnant_rounds: int  # 连续无改善轮数（用于 feedback 衰减）

    # ========== 历史记录 ==========
    history: List[Dict[str, Any]]  # 每轮迭代的记录

    # ========== 配置与输出 ==========
    bars: int  # 小节数
    output_dir: str  # 本次运行的输出目录


def create_initial_state(
    prompt: str,
    bars: int = 8,
    output_dir: str = "",
    melody_file: str = "",
    start_bar: int = -1,
) -> MusicStudioState:
    """
    创建初始状态
    """
    return MusicStudioState(
        # 核心内容
        prompt=prompt,
        melody_dsl="",
        acc_dsl="",
        melody_midi_path="",
        acc_midi_path="",
        melody_tempo=120.0,

        # 来源信息
        melody_source_file=melody_file,
        source_start_bar=start_bar,

        # 当前轮次（初始为空）
        candidate_results=[],

        # 最佳结果（初始为空）
        global_best_result={},

        # 偏好学习（初始为空）
        scorer_preferences="",
        contrast_insight="",

        # 流程控制
        iteration_count=0,
        stagnant_rounds=0,

        # 历史记录
        history=[],

        # 配置与输出
        bars=bars,
        output_dir=output_dir,
    )
