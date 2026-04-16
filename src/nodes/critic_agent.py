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


def normalize_scores_within_round(scores: List[float]) -> List[float]:
    """
    在同轮候选内对分数进行 min-max 归一化到 0-100 范围
    
    这样可以保证：
    1. 同轮候选之间的分数有可比性
    2. 最高分 = 100，最低分 = 0（或接近 0）
    3. 不同轮次的排序依据一致
    
    Args:
        scores: 同轮候选的原始分数列表
    
    Returns:
        归一化后的分数列表（0-100）
    """
    if not scores:
        return []
    
    min_score = min(scores)
    max_score = max(scores)
    
    # 如果所有分数相同，给所有候选 50 分
    if max_score == min_score:
        return [50.0] * len(scores)
    
    # min-max 归一化到 0-100
    normalized = [(s - min_score) / (max_score - min_score) * 100.0 for s in scores]
    return normalized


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
    
    # 第一阶段：收集所有原始分数
    raw_scores = []  # [(candidate_index, nn_score, rule_score, rule_results), ...]
    
    for candidate in candidate_results:
        midi_path = candidate["midi_path"]
        if not os.path.exists(midi_path):
            raise FileNotFoundError(f"伴奏候选 MIDI 文件不存在: {midi_path}")

        # 1. 神经网络评分器
        result = scorer.score_midi_files(melody_midi_path, midi_path)
        nn_score = result.aggregated_score

        # 2. 规则检查（使用修复后的 DSL，与 NN 评分对象一致）
        dsl_text = candidate.get("repaired_tokens") or candidate.get("tokens", "")
        rule_results = run_all_checks(dsl_text) if dsl_text else {"overall_score": 0, "issues": []}
        rule_score = rule_results["overall_score"]

        raw_scores.append((candidate, nn_score, rule_score, rule_results))

    # 第二阶段：同轮归一化 + 融合
    nn_scores = [s[1] for s in raw_scores]
    rule_scores = [s[2] for s in raw_scores]
    
    # 同轮归一化 NN 分数到 0-100
    nn_normalized_list = normalize_scores_within_round(nn_scores)
    
    # Rule 分数已经在 0-100 范围，但也可以归一化以保持一致性
    rule_normalized_list = normalize_scores_within_round(rule_scores)
    
    for i, (candidate, nn_score, rule_score, rule_results) in enumerate(raw_scores):
        nn_normalized = nn_normalized_list[i]
        rule_normalized = rule_normalized_list[i]
        
        # 综合分数：NN 80%，Rule 20%（两者都是同轮归一化后的 0-100）
        combined_score = nn_normalized * 0.8 + rule_normalized * 0.2

        scored_candidate = {
            **candidate,
            "score": combined_score,
            "nn_score": nn_score,
            "nn_normalized": nn_normalized,
            "rule_score": rule_score,
            "rule_normalized": rule_normalized,
            "rule_issues": rule_results["issues"],
        }
        scored_candidates.append(scored_candidate)

        print(f"[Critic Agent] 候选 {candidate['index']} 分数: NN={nn_score:.4f}→{nn_normalized:.1f}, 规则={rule_score:.1f}→{rule_normalized:.1f}, 综合={combined_score:.1f}")
        if rule_results["issues"]:
            for issue in rule_results["issues"][:2]:
                print(f"  [Rule Check] {issue}")

    scored_candidates.sort(key=lambda item: item["score"], reverse=True)
    best_candidate = scored_candidates[0]
    selected_candidate_index = best_candidate["index"]
    
    # === 关键修复：跨轮比较使用原始 NN 分数 ===
    # 同轮归一化分数只用于同轮排序，不用于跨轮比较
    # 这样可以确保 global_best 和 stagnant_rounds 基于绝对质量而非相对排名
    
    # 当前轮最优候选的原始 NN 分数
    current_nn_score = best_candidate["nn_score"]
    
    # 获取上一轮全局最优的原始 NN 分数
    previous_global_best = state.get("global_best_result", {})
    previous_nn_score = previous_global_best.get("nn_score", float("-inf"))
    
    # 使用原始 NN 分数进行跨轮比较（更公平）
    is_new_global_best = current_nn_score > previous_nn_score
    global_best_result = {
        **best_candidate,
        "iteration": iteration_count,
    } if is_new_global_best else previous_global_best

    print("[Critic Agent] 当前轮排序:")
    for rank, candidate in enumerate(scored_candidates, start=1):
        print(f"  {rank}. 候选 {candidate['index']} -> {candidate['score']:.1f} (NN={candidate['nn_normalized']:.1f}, 规则={candidate['rule_normalized']:.1f})")
    if is_new_global_best:
        print(f"[Critic Agent] 历史最优已更新 -> 候选 {best_candidate['index']} (原始NN={current_nn_score:.4f})")
    else:
        print(
            "[Critic Agent] 当前轮未超过历史最优，继续保留 "
            f"第 {previous_global_best.get('iteration', 0) + 1} 轮候选 {previous_global_best.get('index', -1)} "
            f"(原始NN={previous_nn_score:.4f})"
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
                {"index": c["index"], "score": c["score"], "nn_score": c["nn_score"], "nn_normalized": c["nn_normalized"], "rule_score": c["rule_score"], "rule_normalized": c["rule_normalized"]}
                for c in scored_candidates
            ],
            "selected_index": selected_candidate_index,
            "selected_score": best_candidate["score"],
            "selected_nn_score": current_nn_score,  # 原始 NN 分数（用于跨轮比较）
            "global_best_index": global_best_result.get("index", -1),
            "global_best_nn_score": global_best_result.get("nn_score", float("-inf")),  # 原始 NN 分数
            "global_best_iteration": global_best_result.get("iteration"),
            "is_new_global_best": is_new_global_best,
        },
    }

    best_result = global_best_result

    # 更新连续无改善轮数（使用原始 NN 分数）
    new_stagnant = update_stagnant_count(
        current_best_score=current_nn_score,
        previous_best_score=previous_nn_score,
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
