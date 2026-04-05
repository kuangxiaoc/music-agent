"""
旋律智能体节点
默认工作流中不生成旋律，而是加载固定旋律片段
"""

from typing import Any, Dict

from src.tools.melody_loader import MelodyExcerptLoader


_loader = None


def _get_loader() -> MelodyExcerptLoader:
    global _loader
    if _loader is None:
        _loader = MelodyExcerptLoader()
    return _loader


def melody_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[Melody Agent] 正在加载固定旋律片段...")

    loader = _get_loader()
    excerpt = loader.load_excerpt(
        output_dir=state["output_dir"],
        bars=state.get("bars", 8),
        melody_file=state.get("requested_melody_file", ""),
        start_bar=state.get("requested_start_bar", -1),
    )

    print(f"[Melody Agent] 来源文件: {excerpt.source_file}")
    print(f"[Melody Agent] 起始小节: {excerpt.start_bar}")
    print(f"[Melody Agent] Tempo: {excerpt.tempo:.1f} BPM")
    print(f"[Melody Agent] MIDI 文件保存至: {excerpt.midi_path}")

    history_entry = {
        "iteration": state.get("iteration_count", 0),
        "stage": "melody",
        "source_file": excerpt.source_file,
        "start_bar": excerpt.start_bar,
        "bars": excerpt.bars,
        "tempo": excerpt.tempo,
    }

    return {
        "melody_tokens": excerpt.remi_tokens,
        "melody_midi_path": excerpt.midi_path,
        "melody_source_file": excerpt.source_file,
        "source_start_bar": excerpt.start_bar,
        "melody_tempo": excerpt.tempo,
        "history": state.get("history", []) + [history_entry],
    }
