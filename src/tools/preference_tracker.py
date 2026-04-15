"""
偏好稳定性管理机制

功能：
1. 跟踪历史偏好
2. 检测偏好冲突
3. 加权融合新旧偏好
4. 评估偏好置信度
"""

from typing import List, Dict, Optional, Tuple
import re


class PreferenceTracker:
    """
    偏好稳定性跟踪器

    维护历史偏好，检测冲突，并提供稳定的偏好更新策略。
    """

    def __init__(self, max_history: int = 5, conflict_threshold: float = 0.3):
        """
        Args:
            max_history: 最大历史偏好数量
            conflict_threshold: 冲突检测阈值（0-1），越低越宽松
        """
        self.max_history = max_history
        self.conflict_threshold = conflict_threshold
        self.history: List[Dict] = []  # [{"preference": str, "score": float, "iteration": int}]
        self.confidence: float = 1.0  # 当前偏好置信度

    def add_preference(self, preference: str, score: float, iteration: int):
        """
        添加新的偏好到历史

        Args:
            preference: 偏好描述文本
            score: 产生此偏好的分数（用于权重）
            iteration: 迭代轮次
        """
        self.history.append({
            "preference": preference,
            "score": score,
            "iteration": iteration,
        })

        # 限制历史长度
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

    def detect_conflict(self, new_preference: str) -> Tuple[bool, float]:
        """
        检测新偏好与历史偏好是否存在冲突

        Args:
            new_preference: 新偏好描述

        Returns:
            (has_conflict, conflict_score): 是否冲突，冲突程度（0-1）
        """
        if not self.history:
            return False, 0.0

        # 简单关键词重叠检测
        new_keywords = self._extract_keywords(new_preference)
        conflict_count = 0
        total_checks = 0

        for h in self.history[-3:]:  # 只检查最近 3 次
            old_keywords = self._extract_keywords(h["preference"])

            # 计算关键词重叠
            overlap = len(new_keywords & old_keywords)
            union = len(new_keywords | old_keywords)

            if union > 0:
                similarity = overlap / union
                if similarity < self.conflict_threshold:
                    conflict_count += 1
                total_checks += 1

        if total_checks == 0:
            return False, 0.0

        conflict_ratio = conflict_count / total_checks
        has_conflict = conflict_ratio > 0.5

        return has_conflict, conflict_ratio

    def merge_preferences(
        self,
        new_preference: str,
        new_score: float,
        weight_new: float = 0.6,
    ) -> str:
        """
        融合新旧偏好，避免剧烈变化

        Args:
            new_preference: 新偏好
            new_score: 新偏好对应的分数
            weight_new: 新偏好的权重（0-1）

        Returns:
            融合后的偏好描述
        """
        if not self.history:
            return new_preference

        # 计算历史偏好的加权平均（基于分数）
        total_weight = 0
        weighted_preferences = []

        for h in self.history:
            # 分数越高，权重越大
            w = max(0.1, h["score"] / 10.0)  # 归一化分数
            weighted_preferences.append((h["preference"], w))
            total_weight += w

        if total_weight == 0:
            return new_preference

        # 简单拼接策略：保留新偏好 + 历史中最重要的 1-2 条
        merged_parts = [new_preference]

        # 按分数排序，取最重要的历史偏好
        sorted_history = sorted(self.history, key=lambda x: x["score"], reverse=True)
        for h in sorted_history[:2]:
            if h["preference"] and h["preference"] not in merged_parts:
                merged_parts.append(h["preference"][:100])  # 截断避免过长

        # 添加置信度信息
        conflict, conflict_score = self.detect_conflict(new_preference)
        if conflict:
            merged_parts.append(f"注意：此偏好与历史记录存在{conflict_score:.0%}的冲突，需谨慎对待。")

        return " | ".join(merged_parts)

    def get_confidence(self, new_preference: str, score_gap: float) -> float:
        """
        计算当前偏好的置信度

        Args:
            new_preference: 新偏好
            score_gap: 高低分候选的分数差距

        Returns:
            置信度（0-1）
        """
        # 基础置信度：分数差距越大，置信度越高
        base_confidence = min(1.0, score_gap / 2.0)  # 差距 2 分以上视为高置信

        # 历史一致性调整
        if self.history:
            conflict, conflict_score = self.detect_conflict(new_preference)
            if conflict:
                base_confidence *= (1.0 - conflict_score * 0.5)  # 冲突时降低置信度

        self.confidence = base_confidence
        return base_confidence

    def _extract_keywords(self, text: str) -> set:
        """
        从偏好文本中提取关键词

        Args:
            text: 偏好描述文本

        Returns:
            关键词集合
        """
        # 简单关键词提取：移除停用词，保留名词/形容词
        stop_words = {"的", "了", "在", "是", "有", "和", "与", "或", "但", "而", "以", "于", "由", "及", "等", "各", "每", "某", "此", "这", "那", "些", "个", "种", "类", "给", "打", "高分", "倾向", "需要", "应该", "保持", "避免", "提供"}

        # 分词（简单按标点和空格分割）
        words = re.findall(r'[\u4e00-\u9fa5a-zA-Z0-9]+', text.lower())

        # 过滤停用词和短词
        keywords = {w for w in words if w not in stop_words and len(w) > 1}

        # 添加语义映射（将相似概念映射到共同词汇）
        semantic_map = {
            "低频": "低频",
            "低音": "低频",
            "超低音": "低频",
            "根基": "根基",
            "支撑": "根基",
            "稀疏": "稀疏",
            "留白": "稀疏",
            "空隙": "稀疏",
            "呼吸": "稀疏",
            "和声": "和声",
            "和弦": "和声",
            "节奏": "节奏",
            "织体": "节奏",
            "一致": "一致",
            "稳定": "一致",
            "旋律": "旋律",
            "音符": "音符",
            "密度": "密度",
            "高频": "高频",
            "中音": "高频",
            "高音": "高频",
        }

        mapped_keywords = set()
        for kw in keywords:
            mapped = semantic_map.get(kw, kw)
            mapped_keywords.add(mapped)

        return mapped_keywords

    def get_summary(self) -> Dict:
        """
        获取偏好历史摘要

        Returns:
            偏好摘要字典
        """
        if not self.history:
            return {
                "count": 0,
                "preferences": [],
                "avg_score": 0,
                "confidence": self.confidence,
            }

        return {
            "count": len(self.history),
            "preferences": [h["preference"][:100] for h in self.history],
            "avg_score": sum(h["score"] for h in self.history) / len(self.history),
            "confidence": self.confidence,
        }


def stabilize_preference(
    current_preference: str,
    current_score: float,
    history: List[Dict],
    score_gap: float,
) -> str:
    """
    便捷函数：稳定偏好（无需创建 Tracker 实例）

    Args:
        current_preference: 当前偏好
        current_score: 当前分数
        history: 历史偏好列表 [{"preference": str, "score": float}]
        score_gap: 高低分差距

    Returns:
        稳定后的偏好
    """
    tracker = PreferenceTracker()
    for h in history:
        tracker.add_preference(h["preference"], h["score"], h.get("iteration", 0))

    # 检测冲突
    has_conflict, conflict_score = tracker.detect_conflict(current_preference)

    if has_conflict:
        # 有冲突时，融合新旧偏好
        return tracker.merge_preferences(current_preference, current_score, weight_new=0.5)
    else:
        # 无冲突时，直接使用新偏好
        return current_preference
