"""
旋律片段加载工具
从现成旋律 MIDI 中随机或按指定小节切分固定长度片段
"""

import os
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pretty_midi

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config
from src.tools.dsl_converter import DSLConverter


@dataclass
class MelodyExcerpt:
    source_file: str
    start_bar: int
    bars: int
    midi_path: str
    dsl_text: str  # 旋律的 DSL 文本
    tempo: float  # 旋律的 tempo


class MelodyExcerptLoader:
    def __init__(self, converter: Optional[DSLConverter] = None):
        self.converter = converter or DSLConverter()

    def load_excerpt(
        self,
        output_dir: str,
        bars: int = 8,
        melody_file: str = "",
        start_bar: int = -1,
    ) -> MelodyExcerpt:
        source_file = self._resolve_source_file(melody_file)
        excerpt_start_bar = self._resolve_start_bar(source_file, bars=bars, start_bar=start_bar)
        excerpt_pm = self._slice_midi(source_file, start_bar=excerpt_start_bar, bars=bars)

        os.makedirs(output_dir, exist_ok=True)
        midi_path = os.path.join(output_dir, "melody.mid")
        excerpt_pm.write(midi_path)
        dsl_text = self.converter.midi_to_dsl(midi_path, target_bars=bars)
        
        # 获取 tempo
        tempo = self._infer_tempo(excerpt_pm)

        return MelodyExcerpt(
            source_file=source_file,
            start_bar=excerpt_start_bar,
            bars=bars,
            midi_path=midi_path,
            dsl_text=dsl_text,
            tempo=tempo,
        )

    def _resolve_source_file(self, melody_file: str) -> str:
        if melody_file:
            path = os.path.abspath(melody_file)
            if not os.path.exists(path):
                raise FileNotFoundError(f"旋律文件不存在: {path}")
            return path

        example_dir = os.path.abspath(config.MELODY_EXAMPLE_DIR)
        if not os.path.isdir(example_dir):
            raise FileNotFoundError(f"旋律示例目录不存在: {example_dir}")

        candidates = sorted(
            os.path.join(example_dir, name)
            for name in os.listdir(example_dir)
            if name.lower().endswith((".mid", ".midi"))
        )
        if not candidates:
            raise FileNotFoundError(f"旋律示例目录中没有 MIDI 文件: {example_dir}")
        return random.choice(candidates)

    def _resolve_start_bar(self, melody_file: str, bars: int, start_bar: int) -> int:
        pm = pretty_midi.PrettyMIDI(melody_file)
        total_bars = self._infer_total_bars(pm)
        if total_bars < bars:
            raise ValueError(
                f"旋律文件可用小节不足，至少需要 {bars} 小节才能切出 {bars} 小节: {melody_file}"
            )

        max_start_bar = total_bars - bars
        if start_bar >= 0:
            if start_bar > max_start_bar:
                raise ValueError(
                    f"start_bar={start_bar} 超出范围，可选范围为 0..{max_start_bar}: {melody_file}"
                )
            return start_bar
        return random.randint(0, max_start_bar)

    def _slice_midi(self, melody_file: str, start_bar: int, bars: int) -> pretty_midi.PrettyMIDI:
        source_pm = pretty_midi.PrettyMIDI(melody_file)
        start_time, end_time = self._resolve_bar_window(source_pm, start_bar=start_bar, bars=bars)
        target_duration = end_time - start_time

        excerpt_pm = pretty_midi.PrettyMIDI(initial_tempo=self._infer_tempo(source_pm))
        for ts in source_pm.time_signature_changes:
            if start_time <= ts.time < end_time:
                excerpt_pm.time_signature_changes.append(
                    pretty_midi.TimeSignature(ts.numerator, ts.denominator, ts.time - start_time)
                )
        if not excerpt_pm.time_signature_changes and source_pm.time_signature_changes:
            ts = source_pm.time_signature_changes[0]
            excerpt_pm.time_signature_changes.append(
                pretty_midi.TimeSignature(ts.numerator, ts.denominator, 0.0)
            )

        for kc in source_pm.key_signature_changes:
            if start_time <= kc.time < end_time:
                excerpt_pm.key_signature_changes.append(
                    pretty_midi.KeySignature(kc.key_number, kc.time - start_time)
                )

        has_notes = False
        for inst in source_pm.instruments:
            # 只提取旋律轨（program=73, flute）
            if inst.program != 73:
                continue

            new_inst = pretty_midi.Instrument(
                program=inst.program,
                is_drum=inst.is_drum,
                name=inst.name,
            )
            for note in inst.notes:
                if note.end <= start_time or note.start >= end_time:
                    continue
                clipped_start = max(note.start, start_time) - start_time
                clipped_end = min(note.end, end_time) - start_time
                if clipped_end <= clipped_start:
                    continue
                new_inst.notes.append(
                    pretty_midi.Note(
                        velocity=note.velocity,
                        pitch=note.pitch,
                        start=clipped_start,
                        end=clipped_end,
                    )
                )
                has_notes = True
            if new_inst.notes:
                excerpt_pm.instruments.append(new_inst)

        if not has_notes:
            raise ValueError(f"切片后没有音符，无法生成旋律片段: {melody_file}")

        # 确保 excerpt 时长覆盖完整的目标小节数。
        # pretty_midi 的 get_end_time() 只返回最后一个音符的结束时间，
        # 如果末尾有小节没有音符，会导致 scorer 和后续处理认为 MIDI 比预期短。
        # 添加一个不可听的标记音符来撑满时长。
        actual_end = excerpt_pm.get_end_time()
        if actual_end < target_duration - 0.01:
            # 使用第一轨，或创建一个静音轨来放置标记音符
            if excerpt_pm.instruments:
                marker_inst = excerpt_pm.instruments[0]
            else:
                marker_inst = pretty_midi.Instrument(program=0, name="marker")
                excerpt_pm.instruments.append(marker_inst)
            marker_inst.notes.append(
                pretty_midi.Note(
                    velocity=0,
                    pitch=0,
                    start=target_duration - 0.001,
                    end=target_duration,
                )
            )

        return excerpt_pm

    def _resolve_bar_window(self, pm: pretty_midi.PrettyMIDI, start_bar: int, bars: int) -> tuple[float, float]:
        downbeats = pm.get_downbeats()
        if len(downbeats) >= 1:
            start_time = float(downbeats[start_bar])
            end_index = start_bar + bars
            if end_index < len(downbeats):
                return start_time, float(downbeats[end_index])

            bar_lengths = np.diff(downbeats)
            if len(bar_lengths) > 0:
                bar_length = float(np.median(bar_lengths))
            else:
                beats = pm.get_beats()
                if len(beats) >= 2:
                    beat_lengths = np.diff(beats)
                    bar_length = float(np.mean(beat_lengths[-4:]) * 4)
                else:
                    bar_length = 60.0 / float(config.DEFAULT_TEMPO) * 4
            missing_bars = end_index - len(downbeats) + 1
            end_time = float(downbeats[-1]) + missing_bars * bar_length
            return start_time, end_time

        beats = pm.get_beats()
        if len(beats) < 2:
            bar_length = 60.0 / float(config.DEFAULT_TEMPO) * 4
            start_time = start_bar * bar_length
            return start_time, start_time + bars * bar_length

        beat_lengths = np.diff(beats)
        bar_length = float(np.mean(beat_lengths[-4:]) * 4)
        start_time = start_bar * bar_length
        return start_time, start_time + bars * bar_length

    def _infer_total_bars(self, pm: pretty_midi.PrettyMIDI) -> int:
        downbeats = pm.get_downbeats()
        if len(downbeats) >= 2:
            # downbeats 是每个小节的起始时间点，n 个完整小节有 n+1 个 downbeat 点
            # 例如：8 小节音乐 → downbeats 长度为 9（第1小节起点...第9小节起点）
            return len(downbeats) - 1
        beats = pm.get_beats()
        if len(beats) >= 4:
            return max(1, len(beats) // 4)
        return 1

    def _infer_tempo(self, pm: pretty_midi.PrettyMIDI) -> float:
        _, tempo_values = pm.get_tempo_changes()
        if len(tempo_values) > 0:
            return float(tempo_values[0])
        beats = pm.get_beats()
        if len(beats) >= 2:
            beat_lengths = np.diff(beats)
            avg = float(np.mean(beat_lengths))
            if avg > 0:
                return 60.0 / avg
        return float(config.DEFAULT_TEMPO)
