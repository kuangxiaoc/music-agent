"""
规则检查模块

功能：
1. 和弦一致性检查
2. 节奏合理性检查
3. 音区分布检查
4. 密度检查

用于补充单一评分器，提供基础音乐理论规则验证。
"""

import re
from typing import Dict, List, Tuple, Optional


# 音符名称到 MIDI 音高的映射
NOTE_TO_MIDI = {
    'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3,
    'E': 4, 'Fb': 4, 'E#': 5, 'F': 5, 'F#': 6, 'Gb': 6,
    'G': 7, 'G#': 8, 'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10,
    'B': 11, 'Cb': 11
}

# 常见和弦类型（根音到音程）
CHORD_TYPES = {
    'major': [0, 4, 7],
    'minor': [0, 3, 7],
    'dim': [0, 3, 6],
    'aug': [0, 4, 8],
    '7th': [0, 4, 7, 10],
    'maj7': [0, 4, 7, 11],
    'min7': [0, 3, 7, 10],
}


def parse_note(note_str: str) -> Optional[Tuple[int, int, int]]:
    """
    解析音符字符串，返回 (MIDI音高, 音名, 时值)

    Args:
        note_str: 如 "C3/8"

    Returns:
        (midi_pitch, note_name, duration) 或 None
    """
    match = re.match(r'([A-G][b#]?)(\d+)/(\d+)', note_str.strip())
    if not match:
        return None

    note_name = match.group(1)
    octave = int(match.group(2))
    duration = int(match.group(3))

    if note_name not in NOTE_TO_MIDI:
        return None

    midi_pitch = NOTE_TO_MIDI[note_name] + (octave + 1) * 12
    return (midi_pitch, note_name, duration)


def check_chord_consistency(dsl_text: str) -> Dict:
    """
    检查和弦一致性

    检查项：
    - 每个位置的音符是否构成合理和弦
    - 是否存在不和谐音程（如小二度、大七度）
    - 检查所有音程对，不只是相邻音程

    Args:
        dsl_text: DSL 格式的伴奏文本

    Returns:
        {
            "score": 0-100 分数,
            "issues": 问题列表,
            "chord_types": 检测到的和弦类型
        }
    """
    issues = []
    chord_types_found = []
    total_positions = 0
    valid_chord_positions = 0

    # 解析 DSL
    lines = dsl_text.strip().split('\n')
    current_bar = None

    for line in lines:
        line = line.strip()

        if line.startswith('BAR '):
            current_bar = line.split()[1]
            continue

        if line.startswith('P') and ':' in line:
            parts = line.split(':', 1)
            position = parts[0].strip()
            notes_str = parts[1].strip().split()

            if len(notes_str) < 2:
                continue  # 单音符不构成和弦

            total_positions += 1

            # 解析音符
            pitches = []
            for note_str in notes_str:
                parsed = parse_note(note_str)
                if parsed:
                    pitches.append(parsed[0])  # MIDI 音高

            if len(pitches) < 2:
                continue

            # 检查和弦质量
            pitches_sorted = sorted(pitches)
            
            # 检查所有音程对（不只是相邻音程）
            # 这样可以检测大七和弦等（根音到七音是大七度）
            all_intervals = []
            for i in range(len(pitches_sorted)):
                for j in range(i + 1, len(pitches_sorted)):
                    all_intervals.append(pitches_sorted[j] - pitches_sorted[i])

            # 检测不和谐音程：小二度(1)、大七度(11)、小七度(10)在某些情况下
            # 注意：大七度(11)在爵士中是可接受的，这里降低惩罚
            dissonant_intervals = [1]  # 小二度
            mildly_dissonant = [10, 11]  # 小七度、大七度（轻微不和谐）
            
            has_strong_dissonance = any(iv in dissonant_intervals for iv in all_intervals)
            has_mild_dissonance = any(iv in mildly_dissonant for iv in all_intervals)

            if has_strong_dissonance:
                issues.append(f"BAR {current_bar} {position}: 检测到不和谐音程（小二度）")
            elif has_mild_dissonance:
                # 轻微不和谐，不扣分，只记录
                pass
            
            if not has_strong_dissonance:
                valid_chord_positions += 1

            # 尝试识别和弦类型（从最低音作为根音）
            if len(pitches_sorted) >= 3:
                root = pitches_sorted[0]
                intervals_from_root = [p - root for p in pitches_sorted]
                for chord_name, chord_intervals in CHORD_TYPES.items():
                    if intervals_from_root == chord_intervals[:len(intervals_from_root)]:
                        chord_types_found.append(chord_name)
                        break

    # 计算分数
    if total_positions == 0:
        score = 100  # 没有和弦位置，给满分（分解和弦等）
    else:
        score = (valid_chord_positions / total_positions) * 100

    return {
        "score": score,
        "issues": issues,
        "chord_types": list(set(chord_types_found)),
        "total_positions": total_positions,
        "valid_positions": valid_chord_positions,
    }


def check_rhythm_reasonable(dsl_text: str) -> Dict:
    """
    检查节奏合理性

    检查项：
    - 节奏密度（音符数量/小节）
    - 节奏变化是否过于频繁或稀疏
    - 是否存在过多连续空小节

    Args:
        dsl_text: DSL 格式的伴奏文本

    Returns:
        {
            "score": 0-100 分数,
            "issues": 问题列表,
            "avg_density": 平均密度,
            "empty_bars": 连续空小节数
        }
    """
    issues = []
    total_notes = 0
    total_bars = 0
    empty_bars = 0
    max_consecutive_empty = 0
    current_consecutive_empty = 0

    # 解析 DSL
    lines = dsl_text.strip().split('\n')

    for line in lines:
        line = line.strip()

        if line.startswith('BAR '):
            total_bars += 1
            continue

        if line == 'EMPTY':
            empty_bars += 1
            current_consecutive_empty += 1
            max_consecutive_empty = max(max_consecutive_empty, current_consecutive_empty)
            continue
        else:
            current_consecutive_empty = 0

        if line.startswith('P') and ':' in line:
            notes_str = line.split(':', 1)[1].strip().split()
            total_notes += len(notes_str)

    # 计算密度
    avg_density = total_notes / total_bars if total_bars > 0 else 0

    # 检查问题
    if avg_density < 2:
        issues.append(f"节奏过于稀疏（平均每小节 {avg_density:.1f} 个音符）")
    elif avg_density > 12:
        issues.append(f"节奏过于密集（平均每小节 {avg_density:.1f} 个音符）")

    if max_consecutive_empty > 2:
        issues.append(f"存在连续 {max_consecutive_empty} 个空小节")

    # 计算分数（理想密度 4-8）
    if avg_density < 2 or avg_density > 12:
        score = 50
    elif 4 <= avg_density <= 8:
        score = 100
    else:
        # 线性插值
        if avg_density < 4:
            score = 50 + (avg_density - 2) * 25
        else:
            score = 100 - (avg_density - 8) * 6.25
        score = max(50, min(100, score))

    # 空小节扣分
    if max_consecutive_empty > 2:
        score -= 10 * (max_consecutive_empty - 2)

    return {
        "score": max(0, score),
        "issues": issues,
        "avg_density": avg_density,
        "total_notes": total_notes,
        "total_bars": total_bars,
        "empty_bars": empty_bars,
        "max_consecutive_empty": max_consecutive_empty,
    }


def check_pitch_range(dsl_text: str, min_pitch: int = 36, max_pitch: int = 84) -> Dict:
    """
    检查音区分布

    Args:
        dsl_text: DSL 格式的伴奏文本
        min_pitch: 最小 MIDI 音高（默认 C2=36）
        max_pitch: 最大 MIDI 音高（默认 C6=84）

    Returns:
        {
            "score": 0-100 分数,
            "issues": 问题列表,
            "out_of_range_notes": 超出范围的音符数
        }
    """
    issues = []
    out_of_range = 0
    total_notes = 0

    # 解析 DSL
    lines = dsl_text.strip().split('\n')

    for line in lines:
        line = line.strip()

        if line.startswith('P') and ':' in line:
            notes_str = line.split(':', 1)[1].strip().split()

            for note_str in notes_str:
                parsed = parse_note(note_str)
                if parsed:
                    total_notes += 1
                    pitch = parsed[0]
                    if pitch < min_pitch or pitch > max_pitch:
                        out_of_range += 1
                        if out_of_range <= 5:  # 只记录前 5 个
                            issues.append(f"音高 {pitch} 超出推荐范围 [{min_pitch}-{max_pitch}]")

    # 计算分数
    if total_notes == 0:
        score = 100
    else:
        score = (1 - out_of_range / total_notes) * 100

    return {
        "score": score,
        "issues": issues,
        "out_of_range_notes": out_of_range,
        "total_notes": total_notes,
    }


def check_density_balance(dsl_text: str) -> Dict:
    """
    检查密度平衡性

    检查项：
    - 各小节间音符数量是否平衡
    - 是否存在过于突兀的密度变化

    Args:
        dsl_text: DSL 格式的伴奏文本

    Returns:
        {
            "score": 0-100 分数,
            "issues": 问题列表,
            "density_variance": 密度方差
        }
    """
    issues = []
    bar_densities = []

    # 解析 DSL，统计每小节音符数
    lines = dsl_text.strip().split('\n')
    current_bar_notes = 0
    in_bar = False

    for line in lines:
        line = line.strip()

        if line.startswith('BAR '):
            if in_bar:
                bar_densities.append(current_bar_notes)
            current_bar_notes = 0
            in_bar = True
            continue

        if line.startswith('P') and ':' in line:
            notes_str = line.split(':', 1)[1].strip().split()
            current_bar_notes += len(notes_str)

    if in_bar and current_bar_notes >= 0:
        bar_densities.append(current_bar_notes)

    if not bar_densities:
        return {
            "score": 100,
            "issues": [],
            "density_variance": 0,
        }

    # 计算方差
    avg_density = sum(bar_densities) / len(bar_densities)
    variance = sum((d - avg_density) ** 2 for d in bar_densities) / len(bar_densities)
    std_dev = variance ** 0.5

    # 检查是否有突兀变化
    max_jump = max(abs(bar_densities[i+1] - bar_densities[i]) for i in range(len(bar_densities)-1)) if len(bar_densities) > 1 else 0

    if max_jump > 8:
        issues.append(f"小节间音符数量跳跃过大（最大差异 {max_jump} 个）")

    # 计算分数（方差越小，分数越高）
    if std_dev < 2:
        score = 100
    elif std_dev > 8:
        score = 50
    else:
        score = 100 - (std_dev - 2) * 6.25

    return {
        "score": max(50, score),
        "issues": issues,
        "density_variance": variance,
        "avg_density": avg_density,
        "max_density_jump": max_jump,
    }


def run_all_checks(dsl_text: str) -> Dict:
    """
    运行所有规则检查

    Args:
        dsl_text: DSL 格式的伴奏文本

    Returns:
        {
            "overall_score": 总体分数,
            "checks": 各检查项结果
        }
    """
    chord_check = check_chord_consistency(dsl_text)
    rhythm_check = check_rhythm_reasonable(dsl_text)
    range_check = check_pitch_range(dsl_text)
    density_check = check_density_balance(dsl_text)

    # 计算总体分数（加权平均）
    weights = {
        "chord": 0.35,
        "rhythm": 0.30,
        "range": 0.20,
        "density": 0.15,
    }

    overall_score = (
        chord_check["score"] * weights["chord"] +
        rhythm_check["score"] * weights["rhythm"] +
        range_check["score"] * weights["range"] +
        density_check["score"] * weights["density"]
    )

    # 收集所有问题
    all_issues = []
    if chord_check["issues"]:
        all_issues.append(f"和弦问题 ({len(chord_check['issues'])} 个): {chord_check['issues'][:2]}")
    if rhythm_check["issues"]:
        all_issues.append(f"节奏问题 ({len(rhythm_check['issues'])} 个): {rhythm_check['issues'][:2]}")
    if range_check["issues"]:
        all_issues.append(f"音区问题 ({len(range_check['issues'])} 个): {range_check['issues'][:2]}")
    if density_check["issues"]:
        all_issues.append(f"密度问题 ({len(density_check['issues'])} 个): {density_check['issues'][:2]}")

    return {
        "overall_score": overall_score,
        "checks": {
            "chord": chord_check,
            "rhythm": rhythm_check,
            "range": range_check,
            "density": density_check,
        },
        "issues": all_issues,
    }


def generate_rule_feedback(dsl_text: str) -> str:
    """
    生成规则检查反馈文本

    Args:
        dsl_text: DSL 格式的伴奏文本

    Returns:
        反馈文本
    """
    results = run_all_checks(dsl_text)
    score = results["overall_score"]

    if score >= 90:
        quality = "优秀"
    elif score >= 75:
        quality = "良好"
    elif score >= 60:
        quality = "中等"
    else:
        quality = "需改进"

    feedback = f"规则检查总分: {score:.1f}/100 ({quality})\n"

    if results["issues"]:
        feedback += "发现的问题:\n"
        for issue in results["issues"]:
            feedback += f"  - {issue}\n"
    else:
        feedback += "未发现明显问题。"

    return feedback
