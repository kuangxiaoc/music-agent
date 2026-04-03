"""
反馈报告生成器
将评分结果转换为 LLM 可理解的文字反馈
"""

from typing import List, Dict, Any, Optional
import os

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config


class FeedbackGenerator:
    """
    反馈报告生成器
    
    将评分器的数值输出转换为自然语言反馈
    """
    
    def __init__(self, problem_threshold: Optional[float] = None):
        self.problem_threshold = problem_threshold or config.PROBLEM_BAR_THRESHOLD
    
    def generate_report(
        self,
        score: float,
        problem_bars: List[int],
        prefix_delta_wrong: List[float],
        per_bar_analysis: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """
        生成反馈报告
        
        Args:
            score: 总分
            problem_bars: 问题小节列表
            prefix_delta_wrong: 每小节增量分数
            per_bar_analysis: 逐小节分析
        
        Returns:
            反馈报告文本
        """
        lines = []
        
        # 总体概览
        lines.append(f"=== 编曲匹配度评估报告 ===\n")
        lines.append(f"总体匹配分数: {score:.4f}")
        lines.append("说明: 分数主要用于候选间相对比较，不作为绝对评级标准。")
        
        lines.append("")
        
        # 问题定位
        if problem_bars:
            lines.append(f"问题小节定位: 第 {', '.join(map(str, [b + 1 for b in problem_bars]))} 小节")
            lines.append("\n详细分析:")
            
            for bar_idx in problem_bars:
                if bar_idx < len(prefix_delta_wrong):
                    delta = prefix_delta_wrong[bar_idx]
                    lines.append(f"  - 第 {bar_idx + 1} 小节: 增量分数 {delta:.4f} (低于阈值 {self.problem_threshold})")
        else:
            lines.append("未发现明显问题小节。")
        
        lines.append("")
        
        # 逐小节分析
        if per_bar_analysis:
            lines.append("逐小节增量分数:")
            for analysis in per_bar_analysis:
                status_mark = "✗" if analysis["status"] == "problem" else "✓"
                lines.append(f"  第 {analysis['bar']} 小节: {analysis['delta_score']:.4f} {status_mark}")
        
        lines.append("")
        
        # 改进建议
        lines.append("=== 改进建议 ===")
        
        if problem_bars:
            suggestions = self._generate_suggestions(problem_bars, prefix_delta_wrong)
            lines.extend(suggestions)
        else:
            lines.append("整体匹配度良好，建议保持当前的编曲风格。")
        
        return "\n".join(lines)
    
    def _generate_suggestions(
        self,
        problem_bars: List[int],
        prefix_delta_wrong: List[float],
    ) -> List[str]:
        """
        根据问题小节生成改进建议
        
        Args:
            problem_bars: 问题小节列表
            prefix_delta_wrong: 每小节增量分数
        
        Returns:
            建议列表
        """
        suggestions = []
        
        for bar_idx in problem_bars:
            if bar_idx < len(prefix_delta_wrong):
                delta = prefix_delta_wrong[bar_idx]
                
                # 根据分数情况给出不同建议
                if delta < -0.5:
                    suggestions.append(
                        f"第 {bar_idx + 1} 小节存在严重冲突，建议重新编排该小节的和声与节奏。"
                    )
                elif delta < 0:
                    suggestions.append(
                        f"第 {bar_idx + 1} 小节匹配度较低，检查伴奏是否与旋律存在节奏或和声冲突。"
                    )
                else:
                    suggestions.append(
                        f"第 {bar_idx + 1} 小节可以进一步优化，尝试调整伴奏的密度或音高区域。"
                    )
        
        # 通用建议
        suggestions.append("\n通用建议:")
        suggestions.append("- 检查问题小节的和弦进行是否与旋律音协调")
        suggestions.append("- 注意伴奏节奏是否与旋律节奏产生冲突")
        suggestions.append("- 考虑调整伴奏的音高范围，避免与旋律重叠过多")
        
        return suggestions
    
    def generate_summary_for_llm(
        self,
        score: float,
        problem_bars: List[int],
        prefix_delta_wrong: List[float],
    ) -> str:
        """
        生成供 LLM 使用的简洁反馈
        
        Args:
            score: 总分
            problem_bars: 问题小节列表
            prefix_delta_wrong: 每小节增量分数
        
        Returns:
            简洁反馈文本
        """
        parts = [f"匹配分数: {score:.4f}"]
        
        if problem_bars:
            bar_str = ", ".join(str(b + 1) for b in problem_bars)
            parts.append(f"问题小节: {bar_str}")
            
            # 添加具体数值
            details = []
            for bar_idx in problem_bars[:3]:  # 最多显示3个
                if bar_idx < len(prefix_delta_wrong):
                    details.append(f"第{bar_idx + 1}小节增量={prefix_delta_wrong[bar_idx]:.4f}")
            parts.append("详情: " + "; ".join(details))
        else:
            parts.append("无明显问题小节")
        
        return " | ".join(parts)
    
    def format_with_numerical_data(
        self,
        score: float,
        problem_bars: List[int],
        prefix_delta_wrong: List[float],
    ) -> str:
        """
        生成包含数值数据的详细反馈（数值+文字格式）
        
        Args:
            score: 总分
            problem_bars: 问题小节列表
            prefix_delta_wrong: 每小节增量分数
        
        Returns:
            数值+文字的详细反馈
        """
        lines = []
        
        # 数值部分
        lines.append("【数值数据】")
        lines.append(f"aggregated_score: {score:.6f}")
        lines.append(f"prefix_delta_wrong: [{', '.join(f'{x:.4f}' for x in prefix_delta_wrong)}]")
        lines.append(f"problem_bars: {problem_bars}")
        lines.append("")
        
        # 文字描述部分
        lines.append("【文字分析】")
        lines.append(self.generate_report(score, problem_bars, prefix_delta_wrong))
        
        return "\n".join(lines)

    def format_with_tokens(
        self,
        score: float,
        problem_bars: List[int],
        prefix_delta_wrong: List[float],
        melody_tokens: str,
        acc_tokens: str,
    ) -> str:
        """
        生成精简的反馈（token + 分数）
        
        Args:
            score: 总分
            problem_bars: 问题小节列表
            prefix_delta_wrong: 每小节增量分数
            melody_tokens: 旋律 REMI token 序列
            acc_tokens: 伴奏 REMI token 序列
        
        Returns:
            精简反馈文本
        """
        lines = []
        
        # 旋律
        lines.append("【旋律 REMI】")
        lines.append(melody_tokens)
        lines.append("")
        
        # 伴奏
        lines.append("【伴奏 REMI】")
        lines.append(acc_tokens)
        lines.append("")
        
        # 分数
        lines.append("【评分结果】")
        lines.append(f"总分: {score:.4f}")
        lines.append(f"各小节增量分数: [{', '.join(f'{x:.4f}' for x in prefix_delta_wrong)}]")
        lines.append(f"问题小节(增量<0.1): {problem_bars}")
        lines.append("")
        lines.append("说明: 增量分数表示该小节对匹配度的贡献，越低表示该小节旋律与伴奏匹配越差。")
        
        return "\n".join(lines)

    def format_candidate_comparison(
        self,
        candidate_results: List[Dict[str, Any]],
        selected_candidate_index: int,
    ) -> str:
        """
        生成供下一轮伴奏改写使用的候选比较摘要。
        """
        lines = ["【候选排序】"]
        for rank, candidate in enumerate(candidate_results, start=1):
            lines.append(
                f"{rank}. 候选 {candidate['index']} | 分数={candidate['score']:.4f} | 文件={candidate['midi_path']}"
            )

        selected = next(
            (candidate for candidate in candidate_results if candidate["index"] == selected_candidate_index),
            candidate_results[0] if candidate_results else None,
        )
        if selected is None:
            return "\n".join(lines)

        lines.append("")
        lines.append(f"【本轮保留】候选 {selected['index']}，因为它的 aggregated_score 最高。")
        lines.append("【诊断提示】problem_bars 与 prefix_delta_wrong 仅供参考，不要机械对齐。")
        lines.append(f"problem_bars: {selected.get('problem_bars', [])}")
        prefix_delta = selected.get("prefix_delta_wrong", [])
        lines.append(f"prefix_delta_wrong: {[round(value, 4) for value in prefix_delta]}")
        warnings = selected.get("warnings", [])
        if warnings:
            lines.append(f"warnings: {warnings}")
        lines.append("")
        lines.append("请保留当前最佳候选的整体方向，同时给出更优版本。")
        return "\n".join(lines)
