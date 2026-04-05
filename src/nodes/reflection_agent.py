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


_llm_client = None
_memory_store = None


def _get_llm_client() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client


def _get_memory_store() -> MemoryStore:
    global _memory_store
    if _memory_store is None:
        _memory_store = MemoryStore()
    return _memory_store


def reflection_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    反思节点：分析候选差异，沉淀经验，生成改进建议
    
    输入：
        - melody_tokens: 旋律 REMI 序列
        - candidate_results: 候选评分结果
        - skill_library: 当前知识库
    
    输出：
        - skill: 新总结的经验（存入知识库）
        - improvement_suggestion: 具体改进建议（给 Arranger）
        - skill_library: 更新后的知识库
    """
    print("\n[Reflection Agent] 正在分析候选差异...")

    melody_tokens = state["melody_tokens"]
    candidate_results = state.get("candidate_results", [])
    existing_skills = state.get("skill_library", [])
    iteration_count = state.get("iteration_count", 0)

    if not candidate_results:
        print("[Reflection Agent] 无候选结果，跳过分析")
        return {
            "skill": "",
            "improvement_suggestion": "",
        }

    llm = _get_llm_client()
    memory = _get_memory_store()

    # 调用 LLM 分析
    analysis = llm.analyze_candidates(
        melody_tokens=melody_tokens,
        candidate_results=candidate_results,
        existing_skills=existing_skills,
    )

    skill = analysis.get("skill", "")
    suggestion = analysis.get("suggestion", "")

    # 沉淀经验到知识库
    if skill:
        memory.add(skill)
        print(f"[Reflection Agent] 新经验已沉淀: {skill}")

    # 打印分析结果
    print(f"[Reflection Agent] 改进建议: {suggestion}")

    # 构建历史记录
    history_entry = {
        "iteration": iteration_count,
        "stage": "reflection",
        "skill": skill,
        "suggestion": suggestion,
    }

    return {
        "skill": skill,
        "improvement_suggestion": suggestion,
        "skill_library": memory.get_all(),
        "history": state.get("history", []) + [history_entry],
    }
