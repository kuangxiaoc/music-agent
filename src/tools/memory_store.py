"""
记忆持久化存储
将 skill_library 存储到 JSON 文件
"""

import json
import os
from typing import List, Optional

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config


class MemoryStore:
    """
    记忆存储类
    
    将编曲经验持久化到 JSON 文件，支持跨工作流记忆
    """
    
    def __init__(
        self,
        memory_dir: Optional[str] = None,
        filename: Optional[str] = None,
    ):
        """
        初始化记忆存储
        
        Args:
            memory_dir: 存储目录
            filename: 存储文件名
        """
        self.memory_dir = memory_dir or config.MEMORY_DIR
        self.filename = filename or config.SKILL_LIBRARY_FILE
        self.filepath = os.path.join(self.memory_dir, self.filename)
        
        # 确保目录存在
        os.makedirs(self.memory_dir, exist_ok=True)
        
        # 加载已有记忆
        self.skills = self._load()
    
    def _load(self) -> List[str]:
        """
        从文件加载记忆
        
        Returns:
            经验列表
        """
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return []
        return []
    
    def _save(self):
        """
        保存记忆到文件
        """
        with open(self.filepath, 'w', encoding='utf-8') as f:
            json.dump(self.skills, f, ensure_ascii=False, indent=2)
    
    def add(self, skill: str) -> List[str]:
        """
        添加新经验
        
        Args:
            skill: 新经验
        
        Returns:
            更新后的经验列表
        """
        if skill and skill not in self.skills:
            self.skills.append(skill)
            self._save()
        return self.skills
    
    def add_batch(self, new_skills: List[str]) -> List[str]:
        """
        批量添加经验
        
        Args:
            new_skills: 新经验列表
        
        Returns:
            更新后的经验列表
        """
        for skill in new_skills:
            if skill and skill not in self.skills:
                self.skills.append(skill)
        self._save()
        return self.skills
    
    def get_all(self) -> List[str]:
        """
        获取所有经验
        
        Returns:
            经验列表
        """
        return self.skills.copy()
    
    def get_recent(self, n: int = 5) -> List[str]:
        """
        获取最近的 n 条经验
        
        Args:
            n: 数量
        
        Returns:
            最近的 n 条经验
        """
        return self.skills[-n:] if self.skills else []
    
    def clear(self):
        """
        清空所有记忆
        """
        self.skills = []
        self._save()
    
    def __len__(self) -> int:
        return len(self.skills)
    
    def __repr__(self) -> str:
        return f"MemoryStore(skills={len(self.skills)})"
