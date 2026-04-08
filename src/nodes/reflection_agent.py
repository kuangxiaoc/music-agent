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
from src.tools.reflection_strategy import apply_feedback_decay, get_feedback_level
import config


_llm_client = None


def _get_llm_client() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client


def reflection_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    反思节点：分析候选差异，沉淀经验，生成改进建议

    知识库行为由 config.MEMORY_MODE 控制：
        - "none": 不使用知识库，skill 仅存在于运行内 state
        - "run": 运行内记忆，skill 写入 state 但不持久化到文件
        - "global": 全局记忆，skill 持久化到 memory/skill_library.json
    """
    print("\n[Reflection Agent] 正在分析候选差异...")

    melody_dsl = state["melody_dsl"]
    candidate_results = state.get("candidate_results", [])
    existing_skills = state.get("skill_library", [])
    iteration_count = state.get("iteration_count", 0)
    global_best_result = state.get("global_best_result", {})

    if not candidate_results:
        print("[Reflection Agent] 无候选结果，跳过分析")
        return {
            "skill": "",
            "improvement_suggestion": "",
            "improvement_plan": {},
        }

    llm = _get_llm_client()

    # 如果是 global 模式，加载全局知识库作为已有经验
    if config.MEMORY_MODE == "global":
        memory = MemoryStore()
        existing_skills = memory.get_all()

    # 调用 LLM 分析
    analysis = llm.analyze_candidates(
        melody_dsl=melody_dsl,
        candidate_results=candidate_results,
        existing_skills=existing_skills,
        global_best_result=global_best_result,
    )

    skill = analysis.get("skill", "")
    suggestion = analysis.get("suggestion", "")
    plan = analysis.get("plan", {})

    # 应用 feedback 衰减
    stagnant_rounds = state.get("stagnant_rounds", 0)
    feedback_level = get_feedback_level(stagnant_rounds)
    if feedback_level != "full":
        suggestion, plan = apply_feedback_decay(suggestion, plan, stagnant_rounds)
        print(f"[Reflection Agent] feedback 衰减: level={feedback_level}, stagnant_rounds={stagnant_rounds}")

    # 运行内知识库：始终更新 state 中的 skill_library
    updated_skills = list(existing_skills)
    if skill:
        if config.MEMORY_MODE != "none":
            if skill not in updated_skills:
                updated_skills.append(skill)
            print(f"[Reflection Agent] 新经验已记录: {skill[:80]}")

            # global 模式下额外持久化到文件
            if config.MEMORY_MODE == "global":
                memory.add(skill)
        else:
            print(f"[Reflection Agent] memory_mode=none，经验仅作本次建议使用")

    # 打印分析结果
    print(f"[Reflection Agent] 改进建议: {suggestion}")

    # 构建历史记录
    scores = [c.get("score", 0) for c in candidate_results]
    top_score = max(scores) if scores else 0
    bottom_score = min(scores) if scores else 0

    history_entry = {
        "iteration": iteration_count,
        "stage": "reflection",
        "input": {
            "top_score": top_score,
            "bottom_score": bottom_score,
            "existing_skills_count": len(existing_skills),
            "global_best_score": global_best_result.get("score", float("-inf")),
        },
        "output": {
            "skill": skill,
            "suggestion": suggestion[:300] if suggestion else "",
            "plan": plan,
        },
    }

    return {
        "skill": skill,
        "improvement_suggestion": suggestion,
        "improvement_plan": plan,
        "skill_library": updated_skills,
        "history": state.get("history", []) + [history_entry],
    }
