"""
DSL Converter - Bar-based Symbolic Music DSL Converter

将 LLM 输出的 bar-based DSL 转换为 NoteEvent、Pianoroll 和 MIDI。
基于 MUSIC_TOKEN_SCHEME.md 的规范实现。
"""

import re
import os
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any, Union
from enum import Enum

import numpy as np
import pretty_midi

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config


# ============ 常量定义 ============

FRAMES_PER_BAR = 16  # 每小节 16 帧（16分音符网格）
DEFAULT_BARS = 8     # 默认 8 小节
PIANO_PITCH_MIN = 21  # A0
PIANO_PITCH_MAX = 108 # C8
PIANO_PITCH_RANGE = 88  # 108 - 21 + 1


# ============ 音名映射 ============

# 音名 → MIDI 音高（C4 = 60）
PITCH_NAME_TO_MIDI: Dict[str, int] = {}
for octave in range(0, 9):
    base = octave * 12
    # C, C#
    PITCH_NAME_TO_MIDI[f"C{octave}"] = base + 12
    PITCH_NAME_TO_MIDI[f"C#{octave}"] = base + 13
    PITCH_NAME_TO_MIDI[f"D{octave}"] = base + 14
    PITCH_NAME_TO_MIDI[f"D#{octave}"] = base + 15
    PITCH_NAME_TO_MIDI[f"E{octave}"] = base + 16
    PITCH_NAME_TO_MIDI[f"F{octave}"] = base + 17
    PITCH_NAME_TO_MIDI[f"F#{octave}"] = base + 18
    PITCH_NAME_TO_MIDI[f"G{octave}"] = base + 19
    PITCH_NAME_TO_MIDI[f"G#{octave}"] = base + 20
    PITCH_NAME_TO_MIDI[f"A{octave}"] = base + 21
    PITCH_NAME_TO_MIDI[f"A#{octave}"] = base + 22
    PITCH_NAME_TO_MIDI[f"B{octave}"] = base + 23


def midi_to_pitch_name(midi_pitch: int) -> str:
    """MIDI 音高 → 音名"""
    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    octave = (midi_pitch - 12) // 12
    note = (midi_pitch - 12) % 12
    return f"{note_names[note]}{octave}"


# ============ 数据结构 ============

@dataclass(frozen=True)
class NoteEvent:
    """
    解析后的音符事件（符号表示）
    
    属性：
        bar: 小节号（1-8）
        position: 小节内位置（0-15）
        pitch_name: 音名（如 "C4", "F#3"）
        midi_pitch: MIDI 音高（21-108）
        duration: 时值（1-16，以 16 分音符为单位）
    """
    bar: int
    position: int
    pitch_name: str
    midi_pitch: int
    duration: int
    
    @property
    def start_frame(self) -> int:
        """起始帧（全局）"""
        return (self.bar - 1) * FRAMES_PER_BAR + self.position
    
    @property
    def end_frame(self) -> int:
        """结束帧（全局）"""
        return self.start_frame + self.duration
    
    @property
    def crosses_bar(self) -> bool:
        """是否跨小节"""
        return self.position + self.duration > FRAMES_PER_BAR
    
    def to_dsl_line(self) -> str:
        """转为 DSL 格式的音符 token"""
        return f"{self.pitch_name}/{self.duration}"


@dataclass(frozen=True)
class TimedNoteEvent:
    """
    时间对齐的音符事件（执行表示）
    
    用于 pianoroll 编译和评分。
    """
    start_frame: int
    end_frame: int
    pitch_idx: int  # midi_pitch - 21
    bar: int
    position: int
    midi_pitch: int
    duration: int


@dataclass
class ValidationResult:
    """验证结果"""
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    
    # 统计信息
    total_onsets: int = 0
    empty_bars: List[int] = field(default_factory=list)


# ============ DSL Parser ============

class DSLParser:
    """
    DSL 文本解析器
    
    将 LLM 输出的 bar-based DSL 解析为 NoteEvent 列表。
    """
    
    # 正则表达式
    BAR_PATTERN = re.compile(r'^BAR\s+(\d+)$', re.IGNORECASE)
    POSITION_PATTERN = re.compile(r'^P(\d+):\s*(.+)$', re.IGNORECASE)
    NOTE_PATTERN = re.compile(r'^([A-G]#?\d+)/(\d+)$')
    EMPTY_PATTERN = re.compile(r'^EMPTY$', re.IGNORECASE)
    
    def __init__(self, target_bars: int = DEFAULT_BARS):
        self.target_bars = target_bars
    
    def parse(self, dsl_text: str) -> List[NoteEvent]:
        """
        解析 DSL 文本为 NoteEvent 列表
        
        Args:
            dsl_text: DSL 格式的音乐文本
        
        Returns:
            NoteEvent 列表
        
        Raises:
            ValueError: 如果 DSL 格式无效
        """
        events: List[NoteEvent] = []
        lines = dsl_text.strip().split('\n')
        
        current_bar: Optional[int] = None
        seen_bars: set = set()
        
        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
            
            # 检查 BAR 行
            bar_match = self.BAR_PATTERN.match(line)
            if bar_match:
                bar = int(bar_match.group(1))
                if bar < 1 or bar > self.target_bars:
                    raise ValueError(f"行 {line_num}: 小节号 {bar} 超出范围 1-{self.target_bars}")
                if bar in seen_bars:
                    raise ValueError(f"行 {line_num}: 重复的小节号 {bar}")
                if seen_bars and bar != max(seen_bars) + 1:
                    raise ValueError(f"行 {line_num}: 小节号 {bar} 不连续")
                current_bar = bar
                seen_bars.add(bar)
                continue
            
            # 检查 EMPTY 行
            if self.EMPTY_PATTERN.match(line):
                if current_bar is None:
                    raise ValueError(f"行 {line_num}: EMPTY 出现在 BAR 之前")
                continue
            
            # 检查 Position 行
            pos_match = self.POSITION_PATTERN.match(line)
            if pos_match:
                if current_bar is None:
                    raise ValueError(f"行 {line_num}: Position 行出现在 BAR 之前")
                
                position = int(pos_match.group(1))
                if position < 0 or position >= FRAMES_PER_BAR:
                    raise ValueError(f"行 {line_num}: Position {position} 超出范围 0-15")
                
                # 解析音符
                note_tokens = pos_match.group(2).split()
                seen_pitches: set = set()
                
                for token in note_tokens:
                    note_match = self.NOTE_PATTERN.match(token)
                    if not note_match:
                        raise ValueError(f"行 {line_num}: 无效的音符 token '{token}'")
                    
                    pitch_name = note_match.group(1)
                    duration = int(note_match.group(2))
                    
                    if pitch_name not in PITCH_NAME_TO_MIDI:
                        raise ValueError(f"行 {line_num}: 无效的音名 '{pitch_name}'")
                    
                    midi_pitch = PITCH_NAME_TO_MIDI[pitch_name]
                    if midi_pitch < PIANO_PITCH_MIN or midi_pitch > PIANO_PITCH_MAX:
                        raise ValueError(f"行 {line_num}: MIDI 音高 {midi_pitch} 超出钢琴范围")
                    
                    if duration < 1 or duration > FRAMES_PER_BAR:
                        raise ValueError(f"行 {line_num}: 时值 {duration} 超出范围 1-16")
                    
                    # 检查同位置同音高重复
                    if pitch_name in seen_pitches:
                        raise ValueError(f"行 {line_num}: 同位置重复音高 '{pitch_name}'")
                    seen_pitches.add(pitch_name)
                    
                    # 检查跨小节
                    if position + duration > FRAMES_PER_BAR:
                        raise ValueError(f"行 {line_num}: 音符跨小节 (position={position}, duration={duration})")
                    
                    events.append(NoteEvent(
                        bar=current_bar,
                        position=position,
                        pitch_name=pitch_name,
                        midi_pitch=midi_pitch,
                        duration=duration,
                    ))
                continue
            
            # 无法识别的行
            raise ValueError(f"行 {line_num}: 无法识别的行 '{line}'")
        
        # 检查小节数
        if len(seen_bars) != self.target_bars:
            raise ValueError(f"缺少小节: 期望 {self.target_bars} 个，实际 {len(seen_bars)} 个")
        
        return events
    
    def parse_with_repair(self, dsl_text: str) -> Tuple[List[NoteEvent], List[str]]:
        """
        解析 DSL 并自动修复小问题
        
        Args:
            dsl_text: DSL 文本
        
        Returns:
            (NoteEvent 列表, 修复说明列表)
        """
        repairs: List[str] = []
        events: List[NoteEvent] = []
        lines = dsl_text.strip().split('\n')
        
        current_bar: Optional[int] = None
        seen_bars: set = set()
        # 记录每个位置已经出现的音高
        bar_position_pitches: Dict[Tuple[int, int], set] = {}
        
        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
            
            # BAR 行
            bar_match = self.BAR_PATTERN.match(line)
            if bar_match:
                bar = int(bar_match.group(1))
                if 1 <= bar <= self.target_bars and bar not in seen_bars:
                    current_bar = bar
                    seen_bars.add(bar)
                continue
            
            # EMPTY 行
            if self.EMPTY_PATTERN.match(line):
                continue
            
            # Position 行
            pos_match = self.POSITION_PATTERN.match(line)
            if pos_match and current_bar is not None:
                position = int(pos_match.group(1))
                if position < 0 or position >= FRAMES_PER_BAR:
                    continue
                
                note_tokens = pos_match.group(2).split()
                key = (current_bar, position)
                if key not in bar_position_pitches:
                    bar_position_pitches[key] = set()
                
                for token in note_tokens:
                    note_match = self.NOTE_PATTERN.match(token)
                    if not note_match:
                        continue
                    
                    pitch_name = note_match.group(1)
                    duration = int(note_match.group(2))
                    
                    if pitch_name not in PITCH_NAME_TO_MIDI:
                        continue
                    
                    midi_pitch = PITCH_NAME_TO_MIDI[pitch_name]
                    if midi_pitch < PIANO_PITCH_MIN or midi_pitch > PIANO_PITCH_MAX:
                        continue
                    
                    if duration < 1 or duration > FRAMES_PER_BAR:
                        duration = min(max(1, duration), FRAMES_PER_BAR - position)
                    
                    # 处理同音高重复
                    if pitch_name in bar_position_pitches[key]:
                        repairs.append(f"BAR {current_bar} P{position}: 移除重复音高 {pitch_name}")
                        continue
                    bar_position_pitches[key].add(pitch_name)
                    
                    # 处理跨小节
                    if position + duration > FRAMES_PER_BAR:
                        old_duration = duration
                        duration = FRAMES_PER_BAR - position
                        repairs.append(f"BAR {current_bar} P{position}: 截断时值 {old_duration} -> {duration}")
                    
                    events.append(NoteEvent(
                        bar=current_bar,
                        position=position,
                        pitch_name=pitch_name,
                        midi_pitch=midi_pitch,
                        duration=duration,
                    ))
        
        # 补齐缺失的小节
        for bar in range(1, self.target_bars + 1):
            if bar not in seen_bars:
                seen_bars.add(bar)
                repairs.append(f"补齐空小节 BAR {bar}")
        
        return events, repairs


# ============ DSL Generator ============

class DSLGenerator:
    """
    DSL 文本生成器
    
    将 NoteEvent 列表转为 DSL 文本。
    """
    
    def __init__(self, target_bars: int = DEFAULT_BARS):
        self.target_bars = target_bars
    
    def generate(self, events: List[NoteEvent]) -> str:
        """
        将 NoteEvent 列表转为 DSL 文本
        
        Args:
            events: NoteEvent 列表
        
        Returns:
            DSL 格式文本
        """
        # 按小节分组
        bars: Dict[int, Dict[int, List[NoteEvent]]] = {}
        for bar in range(1, self.target_bars + 1):
            bars[bar] = {}
        
        for event in events:
            if 1 <= event.bar <= self.target_bars:
                if event.position not in bars[event.bar]:
                    bars[event.bar][event.position] = []
                bars[event.bar][event.position].append(event)
        
        # 生成文本
        lines: List[str] = []
        
        for bar in range(1, self.target_bars + 1):
            lines.append(f"BAR {bar}")
            
            if not bars[bar]:
                lines.append("EMPTY")
            else:
                # 按位置排序
                for position in sorted(bars[bar].keys()):
                    note_tokens = [e.to_dsl_line() for e in bars[bar][position]]
                    lines.append(f"P{position}: {' '.join(note_tokens)}")
        
        return '\n'.join(lines)
    
    def generate_from_pianoroll(
        self,
        pianoroll: np.ndarray,
        threshold: float = 0.5,
    ) -> str:
        """
        从 pianoroll 生成 DSL
        
        Args:
            pianoroll: (2, T, 88) 的 pianoroll
            threshold: onset 阈值
        
        Returns:
            DSL 文本
        """
        events = pianoroll_to_note_events(pianoroll, threshold)
        return self.generate(events)


# ============ Pianoroll Converter ============

def note_events_to_timed(events: List[NoteEvent]) -> List[TimedNoteEvent]:
    """
    NoteEvent → TimedNoteEvent
    """
    timed: List[TimedNoteEvent] = []
    for e in events:
        timed.append(TimedNoteEvent(
            start_frame=e.start_frame,
            end_frame=e.end_frame,
            pitch_idx=e.midi_pitch - PIANO_PITCH_MIN,
            bar=e.bar,
            position=e.position,
            midi_pitch=e.midi_pitch,
            duration=e.duration,
        ))
    return timed


def note_events_to_pianoroll(
    events: List[NoteEvent],
    num_bars: int = DEFAULT_BARS,
) -> np.ndarray:
    """
    NoteEvent → Dual Pianoroll
    
    Args:
        events: NoteEvent 列表
        num_bars: 小节数
    
    Returns:
        (2, T, 88) 的 pianoroll
    """
    T = num_bars * FRAMES_PER_BAR
    pianoroll = np.zeros((2, T, PIANO_PITCH_RANGE), dtype=np.float32)
    
    for event in events:
        start = event.start_frame
        end = min(event.end_frame, T)
        pitch_idx = event.midi_pitch - PIANO_PITCH_MIN
        
        if 0 <= pitch_idx < PIANO_PITCH_RANGE and start < T:
            # onset channel
            pianoroll[1, start, pitch_idx] = 1.0
            # sustain channel
            pianoroll[0, start:end, pitch_idx] = 1.0
    
    return pianoroll


def pianoroll_to_note_events(
    pianoroll: np.ndarray,
    threshold: float = 0.5,
) -> List[NoteEvent]:
    """
    Dual Pianoroll → NoteEvent
    
    Args:
        pianoroll: (2, T, 88) 的 pianoroll
        threshold: onset 阈值
    
    Returns:
        NoteEvent 列表
    """
    events: List[NoteEvent] = []
    _, T, _ = pianoroll.shape
    
    for pitch_idx in range(PIANO_PITCH_RANGE):
        # 找 onset
        onset_frames = np.where(pianoroll[1, :, pitch_idx] > threshold)[0]
        
        for start in onset_frames:
            # 找结束位置
            end = start + 1
            while end < T and pianoroll[0, end, pitch_idx] > threshold:
                end += 1
            
            bar = start // FRAMES_PER_BAR + 1
            position = start % FRAMES_PER_BAR
            duration = end - start
            midi_pitch = pitch_idx + PIANO_PITCH_MIN
            
            events.append(NoteEvent(
                bar=bar,
                position=position,
                pitch_name=midi_to_pitch_name(midi_pitch),
                midi_pitch=midi_pitch,
                duration=duration,
            ))
    
    # 按起始帧排序
    events.sort(key=lambda e: (e.start_frame, e.midi_pitch))
    return events


# ============ MIDI Converter ============

class DSLConverter:
    """
    DSL 完整转换器
    
    提供 DSL ↔ MIDI ↔ Pianoroll 的完整转换能力。
    """
    
    def __init__(
        self,
        target_bars: int = DEFAULT_BARS,
        steps_per_bar: int = FRAMES_PER_BAR,
        default_velocity: int = 80,
        default_tempo: int = 120,
    ):
        self.target_bars = target_bars
        self.steps_per_bar = steps_per_bar
        self.default_velocity = default_velocity
        self.default_tempo = default_tempo
        
        self.parser = DSLParser(target_bars)
        self.generator = DSLGenerator(target_bars)
    
    # === DSL ↔ NoteEvent ===
    
    def parse_dsl(self, dsl_text: str) -> List[NoteEvent]:
        """解析 DSL 文本"""
        return self.parser.parse(dsl_text)
    
    def parse_dsl_with_repair(self, dsl_text: str) -> Tuple[List[NoteEvent], List[str]]:
        """解析 DSL 并修复"""
        return self.parser.parse_with_repair(dsl_text)
    
    def generate_dsl(self, events: List[NoteEvent]) -> str:
        """生成 DSL 文本"""
        return self.generator.generate(events)
    
    # === DSL ↔ Pianoroll ===
    
    def dsl_to_pianoroll(self, dsl_text: str) -> np.ndarray:
        """DSL → Pianoroll"""
        events = self.parse_dsl(dsl_text)
        return note_events_to_pianoroll(events, self.target_bars)
    
    def pianoroll_to_dsl(self, pianoroll: np.ndarray, threshold: float = 0.5) -> str:
        """Pianoroll → DSL"""
        events = pianoroll_to_note_events(pianoroll, threshold)
        return self.generator.generate(events)
    
    # === DSL ↔ MIDI ===
    
    def dsl_to_midi(
        self,
        dsl_text: str,
        output_path: str,
        tempo: Optional[float] = None,
        program: int = 0,  # 钢琴
        return_repaired_dsl: bool = False,
    ) -> Union[str, Tuple[str, str]]:
        """
        DSL → MIDI 文件
        
        Args:
            dsl_text: DSL 文本
            output_path: 输出路径
            tempo: BPM（默认使用 self.default_tempo）
            program: MIDI program 编号
            return_repaired_dsl: 是否返回修复后的 DSL
        
        Returns:
            默认返回输出路径
            如果 return_repaired_dsl=True，返回 (输出路径, 修复后的 DSL)
        """
        events, repairs = self.parse_dsl_with_repair(dsl_text)
        if repairs:
            print(f"[DSL Converter] 自动修复 {len(repairs)} 处格式问题")
        
        # 生成修复后的 DSL（用于规则检查）
        repaired_dsl = self.generate_dsl(events) if return_repaired_dsl else None
        
        tempo = tempo or self.default_tempo
        
        # 创建 MIDI
        pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
        
        # 设置拍号
        pm.time_signature_changes.append(
            pretty_midi.TimeSignature(4, 4, 0.0)
        )
        
        # 创建乐器轨道
        instrument = pretty_midi.Instrument(program=program)
        
        # 计算时间单位
        seconds_per_step = 60.0 / tempo / 4  # 16分音符的时长
        
        for event in events:
            start_time = event.start_frame * seconds_per_step
            end_time = event.end_frame * seconds_per_step
            
            note = pretty_midi.Note(
                velocity=self.default_velocity,
                pitch=event.midi_pitch,
                start=start_time,
                end=end_time,
            )
            instrument.notes.append(note)
        
        pm.instruments.append(instrument)
        pm.write(output_path)
        
        if return_repaired_dsl:
            return output_path, repaired_dsl
        return output_path
    
    def midi_to_dsl(
        self,
        midi_path: str,
        target_bars: Optional[int] = None,
    ) -> str:
        """
        MIDI → DSL 文本
        
        Args:
            midi_path: MIDI 文件路径
            target_bars: 目标小节数（用于补齐）
        
        Returns:
            DSL 文本
        """
        target_bars = target_bars or self.target_bars
        pm = pretty_midi.PrettyMIDI(midi_path)
        
        # 获取 tempo
        _, tempos = pm.get_tempo_changes()
        tempo = float(tempos[0]) if len(tempos) > 0 else self.default_tempo
        
        seconds_per_step = 60.0 / tempo / 4
        
        events: List[NoteEvent] = []
        
        for instrument in pm.instruments:
            for note in instrument.notes:
                start_frame = int(round(note.start / seconds_per_step))
                end_frame = int(round(note.end / seconds_per_step))
                
                bar = start_frame // FRAMES_PER_BAR + 1
                position = start_frame % FRAMES_PER_BAR
                duration = end_frame - start_frame
                
                if bar < 1 or bar > target_bars:
                    continue
                
                if duration < 1:
                    duration = 1
                if position + duration > FRAMES_PER_BAR:
                    duration = FRAMES_PER_BAR - position
                
                midi_pitch = note.pitch
                if midi_pitch < PIANO_PITCH_MIN or midi_pitch > PIANO_PITCH_MAX:
                    continue
                
                events.append(NoteEvent(
                    bar=bar,
                    position=position,
                    pitch_name=midi_to_pitch_name(midi_pitch),
                    midi_pitch=midi_pitch,
                    duration=duration,
                ))
        
        # 按 (bar, position, pitch) 去重
        seen: set = set()
        unique_events: List[NoteEvent] = []
        for e in events:
            key = (e.bar, e.position, e.pitch_name)
            if key not in seen:
                seen.add(key)
                unique_events.append(e)
        
        return self.generator.generate(unique_events)
    
    # === Validation ===
    
    def validate(
        self,
        events: List[NoteEvent],
        min_onsets: int = 10,
        preferred_onsets: int = 20,
        max_empty_bars: int = 2,
    ) -> ValidationResult:
        """
        验证 NoteEvent 列表
        
        Args:
            events: NoteEvent 列表
            min_onsets: 最小音符数（低于此值需重新生成）
            preferred_onsets: 建议音符数（低于此值警告）
            max_empty_bars: 最大空小节数
        
        Returns:
            ValidationResult
        """
        errors: List[str] = []
        warnings: List[str] = []
        
        # 检查小节覆盖
        bars_with_notes = set(e.bar for e in events)
        empty_bars = [b for b in range(1, self.target_bars + 1) if b not in bars_with_notes]
        
        if len(empty_bars) > max_empty_bars:
            errors.append(f"空小节过多: {empty_bars}")
        
        # 检查音符数
        total_onsets = len(events)
        if total_onsets < min_onsets:
            errors.append(f"音符数不足: {total_onsets} < {min_onsets}")
        elif total_onsets < preferred_onsets:
            warnings.append(f"音符数偏低: {total_onsets} < {preferred_onsets}")
        
        # 检查重叠
        # 按 pitch_idx 构建时间线
        pitch_timeline: Dict[int, List[Tuple[int, int]]] = {}
        for e in events:
            pitch_idx = e.midi_pitch
            if pitch_idx not in pitch_timeline:
                pitch_timeline[pitch_idx] = []
            pitch_timeline[pitch_idx].append((e.start_frame, e.end_frame))
        
        for pitch_idx, intervals in pitch_timeline.items():
            intervals.sort()
            for i in range(len(intervals) - 1):
                if intervals[i][1] > intervals[i + 1][0]:
                    pitch_name = midi_to_pitch_name(pitch_idx + PIANO_PITCH_MIN)
                    warnings.append(f"音高 {pitch_name} 存在重叠")
        
        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            total_onsets=total_onsets,
            empty_bars=empty_bars,
        )
    
    def validate_dsl(self, dsl_text: str, **kwargs) -> ValidationResult:
        """验证 DSL 文本"""
        events = self.parse_dsl(dsl_text)
        return self.validate(events, **kwargs)
