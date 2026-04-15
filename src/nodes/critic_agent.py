"""
评价智能体节点
对每轮伴奏候选逐个评分并按 aggregated_score 排序

增加规则检查作为评分器的补充验证。
"""

import os
from typing import Any, Dict, List

from src.tools.scorer_wrapper import ScorerWrapper
from src.tools.rule_checker import run_all_checks
from src.tools.reflection_strategy import update_stagnant_count


_scorer = None


def _get_scorer() -> ScorerWrapper:
    global _scorer
    if _scorer is None:
        _scorer = ScorerWrapper()
    return _scorer


def critic_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    评分节点：对候选伴奏打分并排序

    评分来源：
    1. 神经网络评分器（PairMatchScorer）
    2. 规则检查（和弦/节奏/音区/密度）

    只负责评分，不做分析。分析由 Reflection Agent 完成。
    """
    print("\n[Critic Agent] 正在评估伴奏候选...")

    melody_midi_path = state["melody_midi_path"]
    candidate_results = state.get("candidate_results", [])
    iteration_count = state.get("iteration_count", 0)

    scorer = _get_scorer()

    if not os.path.exists(melody_midi_path):
        raise FileNotFoundError(f"旋律 MIDI 文件不存在: {melody_midi_path}")
    if not candidate_results:
        raise ValueError("当前轮没有可评分的伴奏候选")

    scored_candidates: List[Dict[str, Any]] = []

    for candidate in candidate_results:
        midi_path = candidate["midi_path"]
        if not os.path.exists(midi_path):
            raise FileNotFoundError(f"伴奏候选 MIDI 文件不存在: {midi_path}")

        # 1. 神经网络评分器
        result = scorer.score_midi_files(melody_midi_path, midi_path)
        nn_score = result.aggregated_score

        # 2. 规则检查（从 tokens/DSL 中检查）
        dsl_text = candidate.get("tokens", "")
        rule_results = run_all_checks(dsl_text) if dsl_text else {"overall_score": 0, "issues": []}
        rule_score = rule_results["overall_score"]

        # 3. 综合分数（神经网络评分为主，规则检查为辅）
        # 规则检查归一化到 0-1 范围，权重 20%
        combined_score = nn_score * 0.8 + (rule_score / 100.0) * 0.2

        scored_candidate = {
            **candidate,
            "score": combined_score,
            "nn_score": nn_score,
            "rule_score": rule_score,
            "rule_issues": rule_results["issues"],
        }
        scored_candidates.append(scored_candidate)

        print(f"[Critic Agent] 候选 {candidate['index']} 分数: NN={nn_score:.4f}, 规则={rule_score:.1f}, 综合={combined_score:.4f}")
        if rule_results["issues"]:
            for issue in rule_results["issues"][:2]:
                print(f"  [Rule Check] {issue}")

    scored_candidates.sort(key=lambda item: item["score"], reverse=True)
    best_candidate = scored_candidates[0]
    selected_candidate_index = best_candidate["index"]
    round_best_result = {
        **best_candidate,
        "iteration": iteration_count,
    }
    previous_global_best = state.get("global_best_result", {})
    previous_global_score = previous_global_best.get("score", float("-inf"))
    is_new_global_best = best_candidate["score"] > previous_global_score
    global_best_result = round_best_result if is_new_global_best else previous_global_best

    print("[Critic Agent] 当前轮排序:")
    for rank, candidate in enumerate(scored_candidates, start=1):
        print(f"  {rank}. 候选 {candidate['index']} -> {candidate['score']:.4f} (NN={candidate['nn_score']:.4f}, 规则={candidate['rule_score']:.1f})")
    if is_new_global_best:
        print(f"[Critic Agent] 历史最优已更新 -> 候选 {best_candidate['index']} ({best_candidate['score']:.4f})")
    else:
        print(
            "[Critic Agent] 当前轮未超过历史最优，继续保留 "
            f"第 {previous_global_best.get('iteration', 0) + 1} 轮候选 {previous_global_best.get('index', -1)} "
            f"({previous_global_best.get('score', float('-inf')):.4f})"
        )

    # 构建简化的 history_entry
    history_entry = {
        "iteration": iteration_count,
        "stage": "critic",
        "input": {
            "melody_midi_path": melody_midi_path,
            "num_candidates": len(candidate_results),
        },
        "output": {
            "scores": [
                {"index": c["index"], "score": c["score"], "nn_score": c["nn_score"], "rule_score": c["rule_score"]}
                for c in scored_candidates
            ],
            "selected_index": selected_candidate_index,
            "selected_score": best_candidate["score"],
            "global_best_index": global_best_result.get("index", -1),
            "global_best_score": global_best_result.get("score", float("-inf")),
            "global_best_iteration": global_best_result.get("iteration"),
            "is_new_global_best": is_new_global_best,
        },
    }

    best_result = global_best_result

    # 更新连续无改善轮数
    new_stagnant = update_stagnant_count(
        current_best_score=best_result["score"],
        previous_best_score=previous_global_score,
        current_stagnant=state.get("stagnant_rounds", 0),
    )

    return {
        "acc_dsl": best_result["tokens"],
        "acc_midi_path": best_result["midi_path"],
        "candidate_results": scored_candidates,
        "global_best_result": global_best_result,
        "stagnant_rounds": new_stagnant,
        "iteration_count": iteration_count + 1,
        "history": state.get("history", []) + [history_entry],
    }
