"""
伴奏智能体节点
每轮基于固定旋律生成多个伴奏候选
"""

import os
from typing import Any, Dict, List

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.tools.llm_client import LLMClient
from src.tools.dsl_converter import DSLConverter
import config


_llm_clients = {}

STRATEGY_TEMPERATURES = {
    "conservative": 0.5,
    "balanced": 0.7,
    "exploratory": 0.9,
}
DEFAULT_TEMPERATURE = 0.7


def _candidate_strategy(candidate_index: int, num_candidates: int) -> str:
    if num_candidates <= 1 or candidate_index == 0:
        return "conservative"
    if candidate_index == num_candidates - 1:
        return "exploratory"
    return "balanced"


def _get_llm_client(temperature: float = DEFAULT_TEMPERATURE) -> LLMClient:
    key = round(temperature, 2)
    if key not in _llm_clients:
        _llm_clients[key] = LLMClient(temperature=temperature)
    return _llm_clients[key]


def arranger_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[Arranger Agent] 正在生成伴奏候选...")

    melody_dsl = state["melody_dsl"]
    bars = state.get("bars", 8)
    melody_tempo = state.get("melody_tempo", 120)
    improvement_suggestion = state.get("improvement_suggestion", "")
    improvement_plan = state.get("improvement_plan", {})
    skill_library = state.get("skill_library", [])
    iteration_count = state.get("iteration_count", 0)
    num_candidates = state.get("num_candidates", 3)
    best_accompaniment = state.get("acc_dsl", "")
    output_dir = state["output_dir"]

    # 使用旋律的 tempo 创建 converter
    converter = DSLConverter(target_bars=bars, default_tempo=int(melody_tempo))

    if iteration_count == 0:
        print(f"[Arranger Agent] 首轮生成 {num_candidates} 个伴奏候选...")
        print(f"[Arranger Agent] 使用旋律 Tempo: {melody_tempo:.1f} BPM")
    else:
        print(f"[Arranger Agent] 第 {iteration_count + 1} 轮生成 {num_candidates} 个改进候选...")
        if improvement_suggestion:
            print(f"[Arranger Agent] 改进方向: {improvement_suggestion[:100]}...")

    candidates: List[Dict[str, Any]] = []
    for candidate_index in range(num_candidates):
        strategy = _candidate_strategy(candidate_index, num_candidates) if config.ENABLE_STRATEGY else None
        temp = STRATEGY_TEMPERATURES.get(strategy, DEFAULT_TEMPERATURE) if config.ENABLE_STRATEGY else DEFAULT_TEMPERATURE
        llm = _get_llm_client(temperature=temp)
        acc_dsl = llm.generate_accompaniment(
            melody_dsl=melody_dsl,
            feedback=improvement_suggestion if improvement_suggestion else None,
            skills=skill_library if skill_library else None,
            bars=bars,
            existing_accompaniment=best_accompaniment if best_accompaniment else None,
            candidate_index=candidate_index,
            candidate_strategy=strategy,
            improvement_plan=improvement_plan if improvement_plan else None,
        )
        midi_path = os.path.join(output_dir, f"candidate_r{iteration_count}_c{candidate_index}.mid")
        converter.dsl_to_midi(acc_dsl, midi_path, tempo=melody_tempo)
        print(f"[Arranger Agent] 候选 {candidate_index} ({strategy}, temp={temp:.1f}) 已保存: {midi_path}")

        candidates.append(
            {
                "index": candidate_index,
                "strategy": strategy,
                "tokens": acc_dsl,  # 保留 tokens 键名，内容为 DSL
                "midi_path": midi_path,
            }
        )

    # 构建带 input/output 的 history_entry
    history_entry = {
        "iteration": iteration_count,
        "stage": "arranger",
        "input": {
            "skill_library": skill_library[-3:] if skill_library else [],  # 最近3条经验
            "improvement_suggestion": improvement_suggestion[:200] if improvement_suggestion else None,
            "improvement_plan": improvement_plan,
        },
        "output": {
            "candidates": [
                {
                    "index": c["index"],
                    "strategy": c["strategy"],
                    "midi_path": c["midi_path"],
                    "tokens_preview": c["tokens"][:200],
                }
                for c in candidates
            ]
        },
    }

    return {
        "candidate_results": candidates,
        "history": state.get("history", []) + [history_entry],
    }
