"""
评分器封装
将 student_match_scorer 封装为易用的接口
"""

import os
import sys
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

# 添加项目根目录和评分器路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
scorer_path = os.path.join(project_root, "student_match_scorer")
sys.path.insert(0, scorer_path)
sys.path.insert(0, project_root)

from mel_acc_student import PairMatchScorer
import config


@dataclass
class ScoringResult:
    """评分结果"""
    aggregated_score: float
    window_scores: List[Dict[str, Any]]
    problem_bars: List[int]  # 问题小节索引
    prefix_delta_wrong: List[float]  # 每小节增量
    warnings: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "aggregated_score": self.aggregated_score,
            "window_scores": self.window_scores,
            "problem_bars": self.problem_bars,
            "prefix_delta_wrong": self.prefix_delta_wrong,
            "warnings": self.warnings,
        }


class ScorerWrapper:
    """
    评分器封装类
    
    封装 PairMatchScorer，提供简化的接口和问题定位功能
    """
    
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        config_path: Optional[str] = None,
        device: str = "auto",
    ):
        """
        初始化评分器
        
        Args:
            checkpoint_path: 模型权重路径（默认使用 student_match_scorer 中的）
            config_path: 配置文件路径
            device: 计算设备 ("auto", "cpu", "cuda")
        """
        if checkpoint_path is None:
            checkpoint_path = os.path.join(
                scorer_path, "checkpoints", "best_model.pth"
            )
        if config_path is None:
            config_path = os.path.join(
                scorer_path, "checkpoints", "config.json"
            )
        
        self.scorer = PairMatchScorer(
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            device=device,
        )
        self.problem_threshold = config.PROBLEM_BAR_THRESHOLD
    
    def score_midi_files(
        self,
        melody_path: str,
        accompaniment_path: str,
        melody_track: str = "auto",
        accompaniment_track: str = "auto",
        window_bars: Optional[int] = None,
        hop_bars: Optional[int] = None,
    ) -> ScoringResult:
        """
        评分 MIDI 文件对
        
        Args:
            melody_path: 旋律 MIDI 文件路径
            accompaniment_path: 伴奏 MIDI 文件路径
            melody_track: 旋律轨道指定
            accompaniment_track: 伴奏轨道指定
            window_bars: 窗口大小（小节数）
            hop_bars: 滑动步长
        
        Returns:
            ScoringResult 对象
        """
        window_bars = window_bars or config.WINDOW_BARS
        
        result = self.scorer.score_pair(
            melody_path=melody_path,
            accompaniment_path=accompaniment_path,
            melody_track=melody_track,
            accompaniment_track=accompaniment_track,
            window_bars=window_bars,
            hop_bars=hop_bars,
        )
        
        # 提取问题小节
        problem_bars = []
        all_prefix_delta = []
        
        for window in result.window_scores:
            prefix_delta = window.prefix_delta_wrong
            all_prefix_delta.extend(prefix_delta)
            
            # 找出增量低于阈值的小节
            start_bar = window.start_bar
            for i, delta in enumerate(prefix_delta):
                if delta < self.problem_threshold:
                    problem_bars.append(start_bar + i)
        
        # 去重并排序
        problem_bars = sorted(set(problem_bars))
        
        return ScoringResult(
            aggregated_score=result.aggregated_score,
            window_scores=[w.__dict__ for w in result.window_scores],
            problem_bars=problem_bars,
            prefix_delta_wrong=all_prefix_delta,
            warnings=result.warnings,
        )
    
    def is_acceptable(self, score: float) -> bool:
        """
        检查分数是否达到阈值
        
        Args:
            score: 匹配分数
        
        Returns:
            是否可接受
        """
        return score >= config.SCORE_THRESHOLD
    
    def get_detailed_feedback(
        self,
        melody_path: str,
        accompaniment_path: str,
    ) -> Dict[str, Any]:
        """
        获取详细的评分反馈（包含诊断信息）
        
        Args:
            melody_path: 旋律 MIDI 文件路径
            accompaniment_path: 伴奏 MIDI 文件路径
        
        Returns:
            包含详细反馈的字典
        """
        result = self.score_midi_files(melody_path, accompaniment_path)
        
        feedback = {
            "score": result.aggregated_score,
            "acceptable": self.is_acceptable(result.aggregated_score),
            "problem_bars": result.problem_bars,
            "prefix_delta_wrong": result.prefix_delta_wrong,
            "per_bar_analysis": [],
            "warnings": result.warnings,
        }
        
        # 逐小节分析
        for i, delta in enumerate(result.prefix_delta_wrong):
            bar_feedback = {
                "bar": i + 1,
                "delta_score": delta,
                "status": "problem" if delta < self.problem_threshold else "good",
            }
            feedback["per_bar_analysis"].append(bar_feedback)
        
        return feedback
