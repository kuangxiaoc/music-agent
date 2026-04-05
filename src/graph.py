"""
LangGraph 工作流定义
默认工作流为：固定旋律 -> 生成多候选伴奏 -> 评分排序 -> 反思沉淀 -> 迭代改进
"""

import json
import os
import re
from datetime import datetime
from typing import Literal

import pretty_midi
from langgraph.graph import END, StateGraph

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.nodes.arranger_agent import arranger_agent_node
from src.nodes.critic_agent import critic_agent_node
from src.nodes.melody_agent import melody_agent_node
from src.nodes.reflection_agent import reflection_agent_node
from src.state import MusicStudioState, create_initial_state
from src.tools.memory_store import MemoryStore


def should_continue(state: MusicStudioState) -> Literal["end", "continue"]:
    """
    条件边：仅根据候选轮数决定是否继续
    """
    iteration = state["iteration_count"]
    max_iter = state.get("max_iterations", config.MAX_ITERATIONS)

    if iteration >= max_iter:
        print(f"\n[Workflow] 已完成 {iteration} 轮候选比较，结束流程")
        return "end"

    print(f"\n[Workflow] 进入下一轮伴奏候选生成 ({iteration + 1}/{max_iter})")
    return "continue"


def build_workflow() -> StateGraph:
    workflow = StateGraph(MusicStudioState)
    workflow.add_node("Melody", melody_agent_node)
    workflow.add_node("Arranger", arranger_agent_node)
    workflow.add_node("Critic", critic_agent_node)
    workflow.add_node("Reflection", reflection_agent_node)

    workflow.set_entry_point("Melody")
    workflow.add_edge("Melody", "Arranger")
    workflow.add_edge("Arranger", "Critic")
    workflow.add_edge("Critic", "Reflection")
    workflow.add_conditional_edges(
        "Reflection",
        should_continue,
        {
            "end": END,
            "continue": "Arranger",
        },
    )
    return workflow


def compile_workflow():
    return build_workflow().compile()


class MusicStudio:
    """
    多智能体音乐工作室

    默认流程固定旋律，逐轮生成伴奏候选并按评分排序。
    """

    def __init__(self, max_iterations: int = None):
        self.max_iterations = max_iterations or config.MAX_ITERATIONS
        self.app = compile_workflow()

    def compose(
        self,
        prompt: str,
        bars: int = 8,
        melody_file: str = "",
        start_bar: int = -1,
        num_candidates: int = config.DEFAULT_NUM_CANDIDATES,
    ) -> MusicStudioState:
        if start_bar >= 0 and not melody_file:
            raise ValueError("指定 start_bar 时必须同时提供 --melody-file")
        if num_candidates <= 0:
            raise ValueError("num_candidates 必须大于 0")

        print("=" * 60)
        print("🎵 多智能体音乐工作室启动")
        print("=" * 60)
        print(f"伴奏提示: {prompt}")
        print(f"小节数: {bars}")
        print(f"候选轮数: {self.max_iterations}")
        print(f"每轮候选数: {num_candidates}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        desc = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", prompt)[:10]
        output_dir = os.path.join(config.OUTPUT_DIR, f"{timestamp}_{desc or 'compose'}")
        os.makedirs(output_dir, exist_ok=True)
        initial_skill_library = MemoryStore().get_all()

        print(f"输出目录: {output_dir}")
        print(f"初始知识库条数: {len(initial_skill_library)}")
        print("=" * 60)

        initial_state = create_initial_state(
            prompt=prompt,
            bars=bars,
            max_iterations=self.max_iterations,
            output_dir=output_dir,
            melody_file=melody_file,
            start_bar=start_bar,
            num_candidates=num_candidates,
            skill_library=initial_skill_library,
        )

        result = self.app.invoke(initial_state)
        final_candidate = result.get("global_best_result") or result.get("round_best_result") or {}
        final_acc_midi_path = final_candidate.get("midi_path", result["acc_midi_path"])
        final_score = final_candidate.get("score", result["current_score"])
        final_candidate_index = final_candidate.get("index", result["selected_candidate_index"])
        final_candidate_iteration = final_candidate.get("iteration")

        # 先生成合并 MIDI
        final_midi_path = os.path.join(output_dir, "final_combined.mid")
        try:
            melody_pm = pretty_midi.PrettyMIDI(result["melody_midi_path"])
            acc_pm = pretty_midi.PrettyMIDI(final_acc_midi_path)
            combined = pretty_midi.PrettyMIDI()

            for inst in melody_pm.instruments:
                inst.name = "Melody"
                combined.instruments.append(inst)

            for inst in acc_pm.instruments:
                inst.name = "Accompaniment"
                combined.instruments.append(inst)

            combined.write(final_midi_path)
            print(f"\n[Output] 合并 MIDI 已保存至: {final_midi_path}")
        except Exception as exc:
            print(f"\n[Warning] 合并 MIDI 失败: {exc}")
            final_midi_path = ""

        # 构建新的 history 结构
        history_path = os.path.join(output_dir, "history.json")
        
        # 提取 melody 信息
        melody_info = {
            "source_file": result["melody_source_file"],
            "start_bar": result["source_start_bar"],
            "tempo": result.get("melody_tempo", 120.0),
            "midi_path": result["melody_midi_path"],
            "tokens_preview": result.get("melody_tokens", "")[:200],
        }
        
        # 从 history 中提取各阶段记录
        workflow_records = []
        for entry in result.get("history", []):
            stage = entry.get("stage", "")
            if stage == "melody":
                continue  # melody 信息单独存储
            
            record = {
                "iteration": entry.get("iteration", 0),
                "stage": stage,
                "input": entry.get("input", {}),
                "output": entry.get("output", {}),
            }
            workflow_records.append(record)
        
        history_data = {
            "summary": {
                "prompt": prompt,
                "bars": bars,
                "final_score": final_score,
                "iteration_count": result["iteration_count"],
                "skill_library": result.get("skill_library", []),
                "global_best_iteration": final_candidate_iteration,
                "global_best_candidate_index": final_candidate_index,
            },
            "melody": melody_info,
            "workflow": workflow_records,
            "final_output": {
                "melody_midi": result["melody_midi_path"],
                "accompaniment_midi": final_acc_midi_path,
                "combined_midi": final_midi_path,
            },
        }
        
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history_data, f, ensure_ascii=False, indent=2)
        print(f"\n[History] 迭代历史已保存至: {history_path}")

        print("\n" + "=" * 60)
        print("🎵 创作完成!")
        print("=" * 60)
        print(f"旋律来源: {result['melody_source_file']}")
        print(f"起始小节: {result['source_start_bar']}")
        print(f"最终分数: {final_score:.4f}")
        print(f"候选轮数: {result['iteration_count']}")
        print(f"最终候选索引: {final_candidate_index}")
        if final_candidate_iteration is not None:
            print(f"最佳候选来自第: {final_candidate_iteration + 1} 轮")
        if final_midi_path:
            print(f"合并 MIDI: {final_midi_path}")
        print(f"旋律 MIDI: {result['melody_midi_path']}")
        print(f"伴奏 MIDI: {final_acc_midi_path}")
        print("=" * 60)

        return result

    def get_history(self) -> list:
        return []
