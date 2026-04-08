"""
Reflection 反馈强度控制策略

当连续多轮 global_best 未改善时，逐步减弱反馈强度，
防止 LLM 过度拟合单次反馈导致退化。
"""


# 反馈强度等级
FEEDBACK_FULL = "full"       # 完整反馈：suggestion + improvement_plan
FEEDBACK_REDUCED = "reduced"  # 减弱反馈：仅保留 improvement_plan 的 preserve/avoid
FEEDBACK_MINIMAL = "minimal"  # 最小反馈：仅提示"保持当前最佳，尝试新方向"
FEEDBACK_NONE = "none"        # 无反馈：完全不给建议

# 衰减阈值
STAGNANT_THRESHOLD_REDUCED = 2   # 连续 2 轮无改善 → reduced
STAGNANT_THRESHOLD_MINIMAL = 4   # 连续 4 轮无改善 → minimal
STAGNANT_THRESHOLD_NONE = 6      # 连续 6 轮无改善 → none


def get_feedback_level(stagnant_rounds: int) -> str:
    """
    根据连续无改善轮数返回反馈强度等级。
    """
    if stagnant_rounds >= STAGNANT_THRESHOLD_NONE:
        return FEEDBACK_NONE
    if stagnant_rounds >= STAGNANT_THRESHOLD_MINIMAL:
        return FEEDBACK_MINIMAL
    if stagnant_rounds >= STAGNANT_THRESHOLD_REDUCED:
        return FEEDBACK_REDUCED
    return FEEDBACK_FULL


def apply_feedback_decay(
    suggestion: str,
    improvement_plan: dict,
    stagnant_rounds: int,
) -> tuple[str, dict]:
    """
    根据反馈强度等级，对 suggestion 和 improvement_plan 进行衰减处理。

    Returns:
        (衰减后的 suggestion, 衰减后的 improvement_plan)
    """
    level = get_feedback_level(stagnant_rounds)

    if level == FEEDBACK_NONE:
        return "", {}

    if level == FEEDBACK_MINIMAL:
        return (
            "当前最佳伴奏尚未被超越。请尝试一个明显不同的方向，不必拘泥于已有建议。",
            {"preserve": ["当前历史最优伴奏中被评分验证有效的核心音区和节奏关系"]},
        )

    if level == FEEDBACK_REDUCED:
        # 保留 preserve 和 avoid，去掉 adjust 和 evidence
        reduced_plan = {}
        if improvement_plan:
            preserve = improvement_plan.get("preserve", [])
            avoid = improvement_plan.get("avoid", [])
            if preserve:
                reduced_plan["preserve"] = preserve[:2]
            if avoid:
                reduced_plan["avoid"] = avoid[:2]
        return suggestion[:200] if suggestion else "", reduced_plan

    # FEEDBACK_FULL: 原样返回
    return suggestion, improvement_plan


def update_stagnant_count(
    current_best_score: float,
    previous_best_score: float,
    current_stagnant: int,
) -> int:
    """
    更新连续无改善轮数。

    Args:
        current_best_score: 本轮 global_best 的分数
        previous_best_score: 上一轮 global_best 的分数
        current_stagnant: 当前连续无改善计数

    Returns:
        更新后的连续无改善轮数
    """
    # 首轮没有 previous_best
    if previous_best_score == float("-inf"):
        return 0

    # 判断是否有改善（考虑微小波动的容忍度）
    tolerance = 0.5
    if current_best_score > previous_best_score + tolerance:
        return 0  # 有显著改善，重置计数

    return current_stagnant + 1
