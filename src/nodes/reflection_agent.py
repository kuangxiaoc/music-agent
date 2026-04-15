"""
反思智能体节点
分析候选评分差异，沉淀经验，生成改进建议
"""

import os
from typing import Any, Dict, List

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.tools.llm_client import LLMClient
from src.tools.memory_store import MemoryStore
from src.tools.preference_tracker import PreferenceTracker, stabilize_preference
from src.tools.reflection_strategy import apply_feedback_decay, get_feedback_level
import config


_llm_client = None
_preference_tracker = None


def _get_llm_client() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client


def _get_tracker(state: Dict[str, Any]) -> PreferenceTracker:
    """获取或创建偏好跟踪器（从 state 中恢复）"""
    global _preference_tracker
    if _preference_tracker is None:
        _preference_tracker = PreferenceTracker(max_history=5)

        # 从 history 中恢复偏好历史
        for entry in state.get("history", []):
            if entry.get("stage") == "reflection":
                output = entry.get("output", {})
                pref = output.get("scorer_preferences", "")
                if pref:
                    # 从 critic 输出中获取分数
                    _preference_tracker.add_preference(
                        preference=pref,
                        score=output.get("top_score", 0),
                        iteration=entry.get("iteration", 0),
                    )

    return _preference_tracker


def reflection_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    反思节点：分析候选评分差异，提取评分器偏好

    增加偏好稳定性机制，避免被单轮噪声覆盖。
    """
    print("\n[Reflection Agent] 正在分析候选差异...")

    melody_dsl = state["melody_dsl"]
    candidate_results = state.get("candidate_results", [])
    iteration_count = state.get("iteration_count", 0)

    if not candidate_results:
        print("[Reflection Agent] 无候选结果，跳过分析")
        return {
            "scorer_preferences": "",
            "contrast_insight": "",
        }

    llm = _get_llm_client()
    tracker = _get_tracker(state)

    # 调用 LLM 分析评分差异
    analysis = llm.analyze_candidates(
        melody_dsl=melody_dsl,
        candidate_results=candidate_results,
    )

    raw_preferences = analysis.get("scorer_preferences", "")
    contrast_insight = analysis.get("contrast_insight", "")

    # 计算分数差距（用于置信度评估）
    scores = [c.get("score", 0) for c in candidate_results]
    score_gap = max(scores) - min(scores) if scores else 0

    # 稳定偏好（融合历史偏好，检测冲突）
    if raw_preferences:
        scorer_preferences = stabilize_preference(
            current_preference=raw_preferences,
            current_score=max(scores) if scores else 0,
            history=tracker.history,
            score_gap=score_gap,
        )

        # 添加到跟踪器
        tracker.add_preference(
            preference=scorer_preferences,
            score=max(scores) if scores else 0,
            iteration=iteration_count,
        )
    else:
        scorer_preferences = ""

    # 打印分析结果
    if scorer_preferences:
        print(f"[Reflection Agent] 评分器偏好: {scorer_preferences[:100]}...")
        confidence = tracker.get_confidence(raw_preferences, score_gap)
        print(f"[Reflection Agent] 偏好置信度: {confidence:.0%}")
    if contrast_insight:
        print(f"[Reflection Agent] 差异洞察: {contrast_insight[:100]}...")

    # 构建历史记录
    top_score = max(scores) if scores else 0
    bottom_score = min(scores) if scores else 0

    history_entry = {
        "iteration": iteration_count,
        "stage": "reflection",
        "input": {
            "top_score": top_score,
            "bottom_score": bottom_score,
            "score_gap": score_gap,
        },
        "output": {
            "scorer_preferences": scorer_preferences[:200] if scorer_preferences else "",
            "contrast_insight": contrast_insight[:200] if contrast_insight else "",
            "preference_confidence": tracker.get_confidence(raw_preferences, score_gap),
        },
    }

    return {
        "scorer_preferences": scorer_preferences,
        "contrast_insight": contrast_insight,
        "history": state.get("history", []) + [history_entry],
    }
