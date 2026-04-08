"""
LangGraph 状态定义
定义多智能体音乐工作室的全局状态
"""

from typing import TypedDict, List, Dict, Any, Optional


class MusicStudioState(TypedDict):
    """
    多智能体音乐工作室的全局状态
    """
    
    # ========== 输入 ==========
    prompt: str  # 伴奏创作提示
    
    # ========== 生成内容 ==========
    melody_dsl: str  # 旋律 DSL 文本
    acc_dsl: str  # 伴奏 DSL 文本
    melody_midi_path: str  # 旋律 MIDI 文件路径
    acc_midi_path: str  # 伴奏 MIDI 文件路径
    melody_source_file: str  # 旋律来源文件
    source_start_bar: int  # 旋律片段起始小节
    melody_tempo: float  # 旋律的 tempo (BPM)
    candidate_results: List[Dict[str, Any]]  # 当前轮候选评分结果
    selected_candidate_index: int  # 当前轮选中的候选索引
    round_best_result: Dict[str, Any]  # 当前轮最佳候选
    global_best_result: Dict[str, Any]  # 历史全局最佳候选
    
    # ========== 评分结果 ==========
    current_score: float  # 当前匹配分数
    problem_bars: List[int]  # 问题小节索引（仅供参考）
    prefix_delta_wrong: List[float]  # 每小节增量分数（仅供参考）
    
    # ========== 反思与知识库 ==========
    skill_library: List[str]  # 编曲经验知识库
    skill: str  # 本轮总结的经验
    improvement_suggestion: str  # 给下一轮的改进建议
    improvement_plan: Dict[str, Any]  # 结构化改进计划
    stagnant_rounds: int  # 连续无改善轮数（用于 feedback 衰减）
    
    # ========== 流程控制 ==========
    iteration_count: int  # 当前迭代次数
    max_iterations: int  # 最大迭代次数
    num_candidates: int  # 每轮候选数
    
    # ========== 历史记录 ==========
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
    max_iterations: int = 5,
    output_dir: str = "",
    melody_file: str = "",
    start_bar: int = -1,
    num_candidates: int = 3,
    skill_library: Optional[List[str]] = None,
) -> MusicStudioState:
    """
    创建初始状态
    """
    return MusicStudioState(
        # 输入
        prompt=prompt,
        
        # 生成内容
        melody_dsl="",
        acc_dsl="",
        melody_midi_path="",
        acc_midi_path="",
        melody_source_file="",
        source_start_bar=-1,
        melody_tempo=120.0,
        candidate_results=[],
        selected_candidate_index=-1,
        round_best_result={},
        global_best_result={},
        
        # 评分结果
        current_score=float("-inf"),
        problem_bars=[],
        prefix_delta_wrong=[],
        
        # 反思与知识库
        skill_library=skill_library or [],
        skill="",
        improvement_suggestion="",
        improvement_plan={},
        stagnant_rounds=0,
        
        # 流程控制
        iteration_count=0,
        max_iterations=max_iterations,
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
