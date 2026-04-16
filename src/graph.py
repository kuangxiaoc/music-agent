"""
LangGraph 工作流定义
默认工作流为：固定旋律 -> 生成多候选伴奏 -> 评分排序 -> 反思沉淀 -> 迭代改进
"""

import json
import os
import re
from datetime import datetime
from functools import partial
from typing import Literal, Callable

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


def should_continue(state: MusicStudioState, max_iterations: int, early_stop_threshold: int = 2) -> Literal["end", "continue"]:
    """
    条件边：根据候选轮数和早停机制决定是否继续

    Args:
        state: 当前状态
        max_iterations: 最大迭代轮数
        early_stop_threshold: 连续无改进轮数阈值，达到则早停
    """
    iteration = state["iteration_count"]
    stagnant_rounds = state.get("stagnant_rounds", 0)

    # 早停机制：连续 N 轮无改进则停止
    if stagnant_rounds >= early_stop_threshold and iteration > 0:
        print(f"\n[Workflow] 连续 {stagnant_rounds} 轮无显著改进，触发早停")
        return "end"

    if iteration >= max_iterations:
        print(f"\n[Workflow] 已完成 {iteration} 轮候选比较，结束流程")
        return "end"

    print(f"\n[Workflow] 进入下一轮伴奏候选生成 ({iteration + 1}/{max_iterations})")
    return "continue"


def build_workflow(max_iterations: int = None, mode: str = "full", early_stop_threshold: int = 2) -> StateGraph:
    """
    构建工作流，支持不同协作模式

    Args:
        max_iterations: 最大迭代轮数
        mode: 协作模式 - "single"=单次生成, "feedback"=评分反馈, "full"=+反思学习
        early_stop_threshold: 连续无改进轮数阈值
    """
    workflow = StateGraph(MusicStudioState)
    workflow.add_node("Melody", melody_agent_node)
    workflow.add_node("Arranger", arranger_agent_node)
    workflow.add_node("Critic", critic_agent_node)
    workflow.add_node("Reflection", reflection_agent_node)

    workflow.set_entry_point("Melody")

    # 使用 partial 绑定参数
    should_continue_bound = partial(
        should_continue,
        max_iterations=max_iterations or config.MAX_ITERATIONS,
        early_stop_threshold=early_stop_threshold,
    )

    if mode == "single":
        # Single：单次生成 + 评分（Melody → Arranger → Critic → END）
        # 与 feedback 的区别是不迭代，只做一次评分
        workflow.add_edge("Melody", "Arranger")
        workflow.add_edge("Arranger", "Critic")
        workflow.add_edge("Critic", END)
    elif mode == "feedback":
        # Feedback：评分反馈迭代（Melody → Arranger → Critic → 循环）
        workflow.add_edge("Melody", "Arranger")
        workflow.add_edge("Arranger", "Critic")
        workflow.add_conditional_edges(
            "Critic",
            should_continue_bound,
            {
                "end": END,
                "continue": "Arranger",
            },
        )
    else:  # mode == "full"
        # Full：完整反思学习（Melody → Arranger → Critic → Reflection → 循环）
        workflow.add_edge("Melody", "Arranger")
        workflow.add_edge("Arranger", "Critic")
        workflow.add_edge("Critic", "Reflection")
        workflow.add_conditional_edges(
            "Reflection",
            should_continue_bound,
            {
                "end": END,
                "continue": "Arranger",
            },
        )

    return workflow


def compile_workflow(max_iterations: int = None, mode: str = "full", early_stop_threshold: int = 2):
    return build_workflow(max_iterations, mode, early_stop_threshold).compile()


class MusicStudio:
    """
    多智能体音乐工作室

    默认流程固定旋律，逐轮生成伴奏候选并按评分排序。
    """

    def __init__(self, max_iterations: int = None, mode: str = "full", early_stop_threshold: int = 2):
        self.max_iterations = max_iterations or config.MAX_ITERATIONS
        self.mode = mode
        self.early_stop_threshold = early_stop_threshold
        self.app = compile_workflow(self.max_iterations, self.mode, self.early_stop_threshold)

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
        print(f"协作模式: {self.mode}")
        print(f"反思模式: {'启用' if config.ENABLE_REFLECTION else '禁用'}")
        print(f"知识库模式: {config.MEMORY_MODE}")
        print(f"策略模式: {'启用' if config.ENABLE_STRATEGY else '禁用'}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        desc = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", prompt)[:10]
        output_dir = os.path.join(config.OUTPUT_DIR, f"{timestamp}_{desc or 'compose'}")
        os.makedirs(output_dir, exist_ok=True)

        print(f"输出目录: {output_dir}")
        print("=" * 60)

        initial_state = create_initial_state(
            prompt=prompt,
            bars=bars,
            output_dir=output_dir,
            melody_file=melody_file,
            start_bar=start_bar,
        )

        result = self.app.invoke(initial_state)
        final_candidate = result.get("global_best_result") or {}
        final_acc_midi_path = final_candidate.get("midi_path", result["acc_midi_path"])
        
        # === 关键修复：使用原始 NN 分数作为最终分数 ===
        # 不使用归一化分数（不可跨轮比较），改用原始 NN 分数
        final_nn_score = final_candidate.get("nn_score", float("-inf"))
        final_normalized_score = final_candidate.get("score", float("-inf"))  # 保留归一化分数作为参考
        
        final_candidate_index = final_candidate.get("index", -1)
        final_candidate_iteration = final_candidate.get("iteration")

        # 先生成合并 MIDI
        final_midi_path = os.path.join(output_dir, "final_combined.mid")
        try:
            melody_pm = pretty_midi.PrettyMIDI(result["melody_midi_path"])
            acc_pm = pretty_midi.PrettyMIDI(final_acc_midi_path)

            # 从旋律 MIDI 推断 tempo
            _, tempo_values = melody_pm.get_tempo_changes()
            melody_tempo = float(tempo_values[0]) if len(tempo_values) > 0 else float(config.DEFAULT_TEMPO)

            combined = pretty_midi.PrettyMIDI(initial_tempo=melody_tempo)

            # 继承旋律 MIDI 的拍号和调号
            for ts in melody_pm.time_signature_changes:
                combined.time_signature_changes.append(pretty_midi.TimeSignature(ts.numerator, ts.denominator, ts.time))
            for kc in melody_pm.key_signature_changes:
                combined.key_signature_changes.append(pretty_midi.KeySignature(kc.key_number, kc.time))

            # 确定统一时长：取旋律和伴奏的较短者，避免末尾不对齐
            melody_end = melody_pm.get_end_time()
            acc_end = acc_pm.get_end_time()
            min_end = min(melody_end, acc_end)

            for inst in melody_pm.instruments:
                inst.name = "Melody"
                # 截断旋律中超出统一时长的音符
                inst.notes = [n for n in inst.notes if n.start < min_end]
                if inst.notes:
                    combined.instruments.append(inst)

            for inst in acc_pm.instruments:
                inst.name = "Accompaniment"
                # 截断伴奏中超出统一时长的音符
                inst.notes = [n for n in inst.notes if n.start < min_end]
                if inst.notes:
                    combined.instruments.append(inst)

            if not combined.instruments:
                raise ValueError("合并后没有音符")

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
            "dsl_preview": result.get("melody_dsl", "")[:300],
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
                "final_score": final_nn_score,  # 使用原始 NN 分数（可跨轮比较）
                "final_normalized_score": final_normalized_score,  # 归一化分数（仅供参考）
                "iteration_count": result["iteration_count"],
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
        print(f"最终分数 (原始NN): {final_nn_score:.4f}")
        print(f"归一化分数 (参考): {final_normalized_score:.1f}")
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
