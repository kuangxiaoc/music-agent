"""
反思智能体节点
负责分析错误并总结经验
"""

import os
import re
from typing import Dict, Any

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config
from src.tools.llm_client import LLMClient


# 初始化客户端（延迟加载）
_llm_client = None


def _get_llm_client() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client


def reflection_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    反思智能体节点
    
    分析评分反馈，总结编曲经验，判断问题归属，更新经验库
    
    Args:
        state: 当前全局状态
    
    Returns:
        更新后的状态字段
    """
    print("\n[Reflection Agent] 正在反思与总结...")
    
    # 获取参数
    feedback_report = state["feedback_report"]
    skill_library = state.get("skill_library", [])
    iteration_count = state.get("iteration_count", 0)
    
    # 获取客户端
    llm = _get_llm_client()
    
    # 反思并总结新经验，同时判断问题归属
    reflection_result = llm.reflect_and_route(
        feedback=feedback_report,
        skills=skill_library,
    )
    
    new_skill = reflection_result.get("skill", "")
    modification_target = reflection_result.get("target", "accompaniment")
    
    print(f"[Reflection Agent] 总结出新经验: {new_skill}")
    print(f"[Reflection Agent] 问题归属: {modification_target}")
    
    # 更新经验库
    updated_skills = skill_library + [new_skill] if new_skill else skill_library
    print(f"[Reflection Agent] 经验库已更新，共 {len(updated_skills)} 条经验")
    
    # 记录历史
    history_entry = {
        "iteration": iteration_count,
        "stage": "reflection",
        "new_skill": new_skill,
        "modification_target": modification_target,
        "skill_count": len(updated_skills),
    }
    
    # 返回更新的状态
    return {
        "skill_library": updated_skills,
        "modification_target": modification_target,
        "history": state.get("history", []) + [history_entry],
    }
