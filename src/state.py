"""
LangGraph 状态定义
定义多智能体音乐工作室的全局状态
"""

from typing import TypedDict, List, Dict, Any, Optional


class MusicStudioState(TypedDict):
    """
    多智能体音乐工作室的全局状态
    
    所有智能体都在不断读取和修改这个全局字典
    """
    
    # ========== 输入 ==========
    prompt: str  # 用户的初始创作提示（如"写一段欢快的C大调旋律"）
    
    # ========== 生成内容 ==========
    melody_tokens: str  # 生成的旋律 REMI token 序列
    acc_tokens: str  # 生成的伴奏 REMI token 序列
    melody_midi_path: str  # 旋律 MIDI 文件路径
    acc_midi_path: str  # 伴奏 MIDI 文件路径
    melody_source_file: str  # 旋律来源文件
    source_start_bar: int  # 旋律片段起始小节
    candidate_results: List[Dict[str, Any]]  # 当前轮候选评分结果
    selected_candidate_index: int  # 当前轮选中的候选索引
    
    # ========== 评分结果 ==========
    current_score: float  # 当前匹配分数
    problem_bars: List[int]  # 问题小节索引列表
    prefix_delta_wrong: List[float]  # 每小节增量分数
    feedback_report: str  # 反馈报告（文字描述）
    
    # ========== 记忆库 ==========
    skill_library: List[str]  # 编曲经验库（持久化存储）
    
    # ========== 流程控制 ==========
    iteration_count: int  # 当前迭代次数
    max_iterations: int  # 最大迭代次数
    score_threshold: float  # 目标分数阈值
    candidate_round: int  # 候选轮次
    num_candidates: int  # 每轮候选数
    
    # ========== 历史记录（用于论文实验）==========
    history: List[Dict[str, Any]]  # 每轮迭代的记录
    
    # ========== 其他 ==========
    bars: int  # 小节数
    warnings: List[str]  # 警告信息
    output_dir: str  # 本次运行的输出目录
    requested_melody_file: str  # CLI 指定的旋律文件
    requested_start_bar: int  # CLI 指定的起始小节，-1 表示随机


def create_initial_state(
    prompt: str,
    bars: int = 8,
    skill_library: Optional[List[str]] = None,
    max_iterations: int = 5,
    score_threshold: float = 0.8,
    output_dir: str = "",
    melody_file: str = "",
    start_bar: int = -1,
    num_candidates: int = 3,
) -> MusicStudioState:
    """
    创建初始状态
    
    Args:
        prompt: 创作提示
        bars: 小节数
        skill_library: 初始经验库（通常从 MemoryStore 加载）
        max_iterations: 最大迭代次数
        score_threshold: 目标分数阈值
    
    Returns:
        初始化的 MusicStudioState
    """
    return MusicStudioState(
        # 输入
        prompt=prompt,
        
        # 生成内容
        melody_tokens="",
        acc_tokens="",
        melody_midi_path="",
        acc_midi_path="",
        melody_source_file="",
        source_start_bar=-1,
        candidate_results=[],
        selected_candidate_index=-1,
        
        # 评分结果
        current_score=0.0,
        problem_bars=[],
        prefix_delta_wrong=[],
        feedback_report="",
        
        # 记忆库
        skill_library=skill_library or [],
        
        # 流程控制
        iteration_count=0,
        max_iterations=max_iterations,
        score_threshold=score_threshold,
        candidate_round=0,
        num_candidates=num_candidates,
        
        # 历史记录
        history=[],
        
        # 其他
        bars=bars,
        warnings=[],
        output_dir=output_dir,
        requested_melody_file=melody_file,
        requested_start_bar=start_bar,
    )


def record_iteration(
    state: MusicStudioState,
    stage: str,
) -> Dict[str, Any]:
    """
    记录当前迭代状态
    
    Args:
        state: 当前状态
        stage: 阶段名称
    
    Returns:
        迭代记录
    """
    record = {
        "iteration": state["iteration_count"],
        "stage": stage,
        "score": state["current_score"],
        "problem_bars": state["problem_bars"],
        "skill_count": len(state["skill_library"]),
    }
    return record
