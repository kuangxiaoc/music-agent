"""
REMI Token ↔ MIDI 转换器
"""

import re
import os
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

import pretty_midi
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config


@dataclass
class REMIEvent:
    """REMI 事件"""
    event_type: str  # Bar, Position, Pitch, Velocity, Duration
    value: Any
    
    def __str__(self):
        return f"{self.event_type}_{self.value}"


class REMIConverter:
    """
    REMI 格式转换器
    
    REMI 事件序列示例：
    Bar_None Position_0 Pitch_60 Duration_8 Position_8 Pitch_64 Duration_8 ...
    """
    
    # 音符时值映射（以 16 分音符为单位）
    DURATION_MAP = {
        4: "sixteenth",    # 16分音符
        8: "eighth",       # 8分音符
        12: "eighth_triplet",
        16: "quarter",     # 4分音符
        24: "quarter_triplet",
        32: "half",        # 2分音符
        64: "whole",       # 全音符
    }
    
    def __init__(
        self,
        steps_per_bar: int = 16,
        default_velocity: int = 80,
        default_tempo: int = 120,
    ):
        self.steps_per_bar = steps_per_bar
        self.default_velocity = default_velocity
        self.default_tempo = default_tempo
    
    def parse_remi_tokens(self, token_string: str) -> List[REMIEvent]:
        """
        解析 REMI token 字符串为事件列表
        
        Args:
            token_string: REMI token 序列字符串
        
        Returns:
            REMI 事件列表
        """
        events = []
        
        # 使用正则提取 token
        tokens = re.findall(r'(\w+)_(\w+)', token_string)
        
        for event_type, value in tokens:
            if event_type in ["Bar", "Position", "Pitch", "Velocity", "Duration"]:
                # 转换数值类型
                if event_type == "Bar":
                    parsed_value = value  # "None" 或数字
                elif event_type in ["Position", "Pitch", "Velocity", "Duration"]:
                    try:
                        parsed_value = int(value)
                    except ValueError:
                        parsed_value = value
                else:
                    parsed_value = value
                
                events.append(REMIEvent(event_type, parsed_value))
        
        return events
    
    def remi_to_midi(
        self,
        token_string: str,
        output_path: str,
        program: int = 0,  # 默认钢琴
    ) -> str:
        """
        将 REMI token 序列转换为 MIDI 文件
        
        Args:
            token_string: REMI token 序列字符串
            output_path: 输出 MIDI 文件路径
            program: MIDI 乐器编号
        
        Returns:
            MIDI 文件路径
        """
        events = self.parse_remi_tokens(token_string)
        
        # 创建 MIDI 对象
        pm = pretty_midi.PrettyMIDI(initial_tempo=self.default_tempo)
        instrument = pretty_midi.Instrument(program=program)
        
        # 计算每步的时间长度（秒）
        seconds_per_beat = 60.0 / self.default_tempo
        seconds_per_step = seconds_per_beat / 4  # 假设 16 分音符为一拍的四分之一
        
        # 解析事件序列
        current_bar = 0
        current_position = 0
        current_pitch = None
        current_velocity = self.default_velocity
        current_duration = 8  # 默认 8 步（8分音符）
        
        for event in events:
            if event.event_type == "Bar":
                # 小节开始
                current_bar += 1
                current_position = 0
            
            elif event.event_type == "Position":
                current_position = event.value
            
            elif event.event_type == "Pitch":
                current_pitch = event.value
            
            elif event.event_type == "Velocity":
                current_velocity = event.value
            
            elif event.event_type == "Duration":
                current_duration = event.value
                
                # 当遇到 Duration 事件时，说明一个音符描述完成
                if current_pitch is not None:
                    # 计算音符开始时间
                    bar_offset = (current_bar - 1) * self.steps_per_bar if current_bar > 0 else 0
                    start_step = bar_offset + current_position
                    start_time = start_step * seconds_per_step
                    
                    # 音符结束时间
                    end_time = start_time + current_duration * seconds_per_step
                    
                    # 创建音符
                    note = pretty_midi.Note(
                        velocity=current_velocity,
                        pitch=current_pitch,
                        start=start_time,
                        end=end_time,
                    )
                    instrument.notes.append(note)
                    
                    # 重置当前音高
                    current_pitch = None
        
        pm.instruments.append(instrument)
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 保存 MIDI 文件
        pm.write(output_path)
        
        return output_path
    
    def midi_to_remi(self, midi_path: str, target_bars: Optional[int] = None) -> str:
        """
        将 MIDI 文件转换为 REMI token 序列

        Args:
            midi_path: MIDI 文件路径
            target_bars: 如果指定，确保输出恰好包含这么多小节的 Bar_None token
                         （用于补齐末尾无音符的空小节）

        Returns:
            REMI token 序列字符串
        """
        pm = pretty_midi.PrettyMIDI(midi_path)
        
        tokens = []
        
        # 获取所有音符并按时间排序
        all_notes = []
        for instrument in pm.instruments:
            for note in instrument.notes:
                all_notes.append(note)
        all_notes.sort(key=lambda n: n.start)
        
        if not all_notes:
            return ""
        
        # 计算时间参数
        tempo = pm.get_tempo_changes()[1][0] if pm.get_tempo_changes()[1].size > 0 else self.default_tempo
        seconds_per_beat = 60.0 / tempo
        seconds_per_step = seconds_per_beat / 4
        
        # 计算小节和位置
        last_bar = -1
        
        for note in all_notes:
            # 计算音符开始的小节和位置
            start_step = note.start / seconds_per_step
            bar = int(start_step // self.steps_per_bar)
            position = int(start_step % self.steps_per_bar)
            
            # 计算音符时值（步数）
            duration = max(1, int(round((note.end - note.start) / seconds_per_step)))
            
            # 添加 Bar 事件（如果进入新小节）
            if bar > last_bar:
                for b in range(last_bar + 1, bar + 1):
                    tokens.append(f"Bar_None")
                last_bar = bar
            
            # 添加音符事件
            tokens.append(f"Position_{position}")
            tokens.append(f"Pitch_{note.pitch}")
            tokens.append(f"Duration_{duration}")

        # 补齐末尾空小节：确保总小节数达到 target_bars
        if target_bars is not None and last_bar < target_bars - 1:
            for b in range(last_bar + 1, target_bars):
                tokens.append(f"Bar_None")
        elif target_bars is None:
            # 未指定 target_bars 时，根据 MIDI 实际时长推断应有小节数并补齐
            actual_end_time = pm.get_end_time()
            total_steps = actual_end_time / seconds_per_step
            inferred_bars = int(np.ceil(total_steps / self.steps_per_bar))
            if inferred_bars > 0 and last_bar < inferred_bars - 1:
                for b in range(last_bar + 1, inferred_bars):
                    tokens.append(f"Bar_None")

        return " ".join(tokens)
    
    def tokens_to_pianoroll(
        self,
        token_string: str,
        bars: int = 8,
        pitch_range: Tuple[int, int] = (21, 108),  # A0 到 C8
    ) -> np.ndarray:
        """
        将 REMI token 序列转换为钢琴卷帘矩阵
        
        Args:
            token_string: REMI token 序列
            bars: 小节数
            pitch_range: 音高范围 (min_pitch, max_pitch)
        
        Returns:
            形状为 (2, total_steps, num_pitches) 的矩阵
            - 通道 0: 音符持续 (hold)
            - 通道 1: 音符起始 (onset)
        """
        events = self.parse_remi_tokens(token_string)
        
        total_steps = bars * self.steps_per_bar
        num_pitches = pitch_range[1] - pitch_range[0] + 1
        
        # 初始化矩阵
        pianoroll = np.zeros((2, total_steps, num_pitches), dtype=np.float32)
        
        current_bar = 0
        current_position = 0
        current_pitch = None
        current_velocity = self.default_velocity
        current_duration = 8
        
        for event in events:
            if event.event_type == "Bar":
                current_bar = int(event.value) if event.value != "None" else current_bar + 1
            
            elif event.event_type == "Position":
                current_position = event.value
            
            elif event.event_type == "Pitch":
                current_pitch = event.value
            
            elif event.event_type == "Velocity":
                current_velocity = event.value
            
            elif event.event_type == "Duration":
                current_duration = event.value
                
                if current_pitch is not None:
                    # 计算时间位置
                    bar_offset = current_bar * self.steps_per_bar
                    start_step = bar_offset + current_position
                    end_step = min(start_step + current_duration, total_steps)
                    
                    # 检查音高范围
                    pitch_idx = current_pitch - pitch_range[0]
                    if 0 <= pitch_idx < num_pitches:
                        # 设置音符持续
                        if start_step < total_steps:
                            actual_start = max(0, start_step)
                            actual_end = min(end_step, total_steps)
                            pianoroll[0, actual_start:actual_end, pitch_idx] = current_velocity / 127.0
                            # 设置音符起始
                            pianoroll[1, actual_start, pitch_idx] = 1.0
                    
                    current_pitch = None
        
        return pianoroll
