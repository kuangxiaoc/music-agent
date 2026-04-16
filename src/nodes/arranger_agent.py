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
    scorer_preferences = state.get("scorer_preferences", "")
    iteration_count = state.get("iteration_count", 0)
    num_candidates = config.DEFAULT_NUM_CANDIDATES
    output_dir = state["output_dir"]

    # 使用旋律的 tempo 创建 converter
    converter = DSLConverter(target_bars=bars, default_tempo=int(melody_tempo))

    if iteration_count == 0:
        print(f"[Arranger Agent] 首轮生成 {num_candidates} 个伴奏候选...")
        print(f"[Arranger Agent] 使用旋律 Tempo: {melody_tempo:.1f} BPM")
    else:
        print(f"[Arranger Agent] 第 {iteration_count + 1} 轮生成 {num_candidates} 个改进候选...")
        if scorer_preferences:
            print(f"[Arranger Agent] 评分器偏好: {scorer_preferences[:100]}...")

    candidates: List[Dict[str, Any]] = []
    for candidate_index in range(num_candidates):
        # 只用温度控制多样性，不预设策略含义
        temp = STRATEGY_TEMPERATURES.get(
            _candidate_strategy(candidate_index, num_candidates), DEFAULT_TEMPERATURE
        )
        llm = _get_llm_client(temperature=temp)
        acc_dsl = llm.generate_accompaniment(
            melody_dsl=melody_dsl,
            scorer_preferences=scorer_preferences if scorer_preferences else None,
            bars=bars,
        )
        midi_path = os.path.join(output_dir, f"candidate_r{iteration_count}_c{candidate_index}.mid")
        # 获取修复后的 DSL（用于规则检查）
        _, repaired_dsl = converter.dsl_to_midi(acc_dsl, midi_path, tempo=melody_tempo, return_repaired_dsl=True)
        print(f"[Arranger Agent] 候选 {candidate_index} (temp={temp:.1f}) 已保存: {midi_path}")

        candidates.append(
            {
                "index": candidate_index,
                "tokens": acc_dsl,  # 原始 DSL（用于 history 记录）
                "repaired_tokens": repaired_dsl,  # 修复后的 DSL（用于规则检查）
                "midi_path": midi_path,
            }
        )

    # 构建带 input/output 的 history_entry
    history_entry = {
        "iteration": iteration_count,
        "stage": "arranger",
        "input": {
            "scorer_preferences": scorer_preferences[:200] if scorer_preferences else None,
        },
        "output": {
            "candidates": [
                {
                    "index": c["index"],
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
