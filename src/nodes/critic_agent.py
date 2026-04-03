"""
评价智能体节点
对每轮伴奏候选逐个评分并按 aggregated_score 排序
"""

import os
from typing import Any, Dict, List

from src.tools.feedback_generator import FeedbackGenerator
from src.tools.scorer_wrapper import ScorerWrapper


_scorer = None
_feedback_generator = None


def _get_scorer() -> ScorerWrapper:
    global _scorer
    if _scorer is None:
        _scorer = ScorerWrapper()
    return _scorer


def _get_feedback_generator() -> FeedbackGenerator:
    global _feedback_generator
    if _feedback_generator is None:
        _feedback_generator = FeedbackGenerator()
    return _feedback_generator


def critic_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[Critic Agent] 正在评估伴奏候选...")

    melody_midi_path = state["melody_midi_path"]
    candidate_results = state.get("candidate_results", [])
    iteration_count = state.get("iteration_count", 0)

    scorer = _get_scorer()
    feedback_gen = _get_feedback_generator()

    if not os.path.exists(melody_midi_path):
        raise FileNotFoundError(f"旋律 MIDI 文件不存在: {melody_midi_path}")
    if not candidate_results:
        raise ValueError("当前轮没有可评分的伴奏候选")

    scored_candidates: List[Dict[str, Any]] = []
    all_warnings: List[str] = []

    for candidate in candidate_results:
        midi_path = candidate["midi_path"]
        if not os.path.exists(midi_path):
            raise FileNotFoundError(f"伴奏候选 MIDI 文件不存在: {midi_path}")

        result = scorer.score_midi_files(melody_midi_path, midi_path)
        scored_candidate = {
            **candidate,
            "score": result.aggregated_score,
            "problem_bars": result.problem_bars,
            "prefix_delta_wrong": result.prefix_delta_wrong,
            "warnings": result.warnings,
        }
        scored_candidates.append(scored_candidate)
        all_warnings.extend(result.warnings)
        print(f"[Critic Agent] 候选 {candidate['index']} 分数: {result.aggregated_score:.4f}")

    scored_candidates.sort(key=lambda item: item["score"], reverse=True)
    best_candidate = scored_candidates[0]
    selected_candidate_index = best_candidate["index"]

    print("[Critic Agent] 当前轮排序:")
    for rank, candidate in enumerate(scored_candidates, start=1):
        print(f"  {rank}. 候选 {candidate['index']} -> {candidate['score']:.4f}")

    feedback_report = feedback_gen.format_candidate_comparison(
        candidate_results=scored_candidates,
        selected_candidate_index=selected_candidate_index,
    )

    history_entry = {
        "iteration": iteration_count,
        "stage": "critic",
        "selected_candidate_index": selected_candidate_index,
        "selected_score": best_candidate["score"],
        "candidate_results": [
            {
                "index": candidate["index"],
                "score": candidate["score"],
                "midi_path": candidate["midi_path"],
                "problem_bars": candidate["problem_bars"],
                "prefix_delta_wrong": candidate["prefix_delta_wrong"],
            }
            for candidate in scored_candidates
        ],
    }

    dedup_warnings = list(dict.fromkeys(all_warnings))

    return {
        "acc_tokens": best_candidate["tokens"],
        "acc_midi_path": best_candidate["midi_path"],
        "current_score": best_candidate["score"],
        "problem_bars": best_candidate["problem_bars"],
        "prefix_delta_wrong": best_candidate["prefix_delta_wrong"],
        "feedback_report": feedback_report,
        "candidate_results": scored_candidates,
        "selected_candidate_index": selected_candidate_index,
        "warnings": dedup_warnings,
        "iteration_count": iteration_count + 1,
        "candidate_round": iteration_count + 1,
        "history": state.get("history", []) + [history_entry],
    }
