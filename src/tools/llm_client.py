"""
LLM 客户端封装
使用 OpenAI 兼容格式调用 Qwen 等模型
"""

from typing import Optional, List, Dict, Any
import os

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config


class LLMClient:
    """LLM 调用客户端"""
    
    def __init__(
        self,
        model: Optional[str] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: Optional[float] = None,
    ):
        self.model = model or config.LLM_MODEL
        self.api_base = api_base or config.LLM_API_BASE
        self.api_key = api_key or config.LLM_API_KEY or os.getenv("OPENAI_API_KEY", "")
        self.temperature = temperature if temperature is not None else config.LLM_TEMPERATURE
        
        self._client = None
    
    @property
    def client(self) -> ChatOpenAI:
        """延迟初始化客户端"""
        if self._client is None:
            self._client = ChatOpenAI(
                model=self.model,
                base_url=self.api_base,
                api_key=self.api_key,
                temperature=self.temperature,
                max_tokens=config.LLM_MAX_TOKENS,
            )
        return self._client
    
    def chat(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """
        发送对话请求
        
        Args:
            prompt: 用户输入
            system_prompt: 系统提示
            history: 对话历史 [{"role": "user/assistant", "content": "..."}]
        
        Returns:
            模型回复文本
        """
        messages = []
        
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        
        if history:
            for msg in history:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                # assistant 消息在 LangChain 中需要 AIMessage，这里简化处理
        
        messages.append(HumanMessage(content=prompt))
        
        response = self.client.invoke(messages)
        return response.content
    
    def generate_melody(self, prompt: str, bars: int = 8) -> str:
        """
        生成旋律 REMI tokens
        
        Args:
            prompt: 创作提示（如"写一段欢快的C大调旋律"）
            bars: 小节数
        
        Returns:
            REMI 格式的旋律 token 序列
        """
        system_prompt = """你是一位专业的作曲家。请根据用户的要求创作旋律。

输出格式要求：使用 REMI (Revamped MIDI-derived) 事件序列格式，包含以下事件类型：
- Bar: 表示小节开始，格式为 "Bar_None"
- Position: 表示小节内位置，格式为 "Position_X"（X 为 0-15）
- Pitch: 表示音高，格式为 "Pitch_X"（X 为 MIDI 音高，如 60 表示 C4）
- Duration: 表示时值，格式为 "Duration_X"（X 为持续时间）

示例输出：
Bar_None Position_0 Pitch_60 Duration_8 Position_8 Pitch_64 Duration_8 ...

请确保：
1. 输出纯 REMI token 序列，不要有其他解释文字
2. 旋律要有音乐性，符合调性和节奏逻辑
3. 控制在指定的小节数内"""
        
        user_prompt = f"请创作一段 {bars} 小节的旋律。要求：{prompt}"
        return self.chat(user_prompt, system_prompt=system_prompt)
    
    def modify_melody(
        self,
        prompt: str,
        existing_melody: str,
        feedback: str,
        bars: int = 8,
    ) -> str:
        """
        根据反馈修改旋律
        
        Args:
            prompt: 原始创作提示
            existing_melody: 现有旋律 REMI token 序列
            feedback: 反馈报告
            bars: 小节数
        
        Returns:
            修改后的旋律 REMI token 序列
        """
        system_prompt = """你是一位专业的作曲家。请根据反馈修改现有旋律。

输出格式要求：使用 REMI 事件序列格式，包含以下事件类型：
- Bar: 表示小节开始，格式为 "Bar_None"
- Position: 表示小节内位置，格式为 "Position_X"（X 为 0-15）
- Pitch: 表示音高，格式为 "Pitch_X"（X 为 MIDI 音高，如 60 表示 C4）
- Duration: 表示时值，格式为 "Duration_X"（X 为持续时间）

请确保：
1. 输出纯 REMI token 序列，不要有其他解释文字
2. 针对反馈中指出的问题进行改进
3. 保持旋律整体风格和调性
4. 控制在指定的小节数内"""

        user_prompt = f"原始要求：{prompt}\n\n"
        user_prompt += f"现有旋律：\n{existing_melody}\n\n"
        user_prompt += f"反馈（请针对修改）：\n{feedback}\n\n"
        user_prompt += f"请修改这段 {bars} 小节的旋律："
        
        return self.chat(user_prompt, system_prompt=system_prompt)
    
    def generate_accompaniment(
        self,
        melody_tokens: str,
        feedback: Optional[str] = None,
        skills: Optional[List[str]] = None,
        bars: int = 8,
        existing_accompaniment: Optional[str] = None,
        candidate_index: Optional[int] = None,
    ) -> str:
        """
        生成伴奏 REMI tokens
        
        Args:
            melody_tokens: 旋律的 REMI token 序列
            feedback: 上一轮的反馈报告（如有）
            skills: 编曲经验库
            bars: 小节数
            existing_accompaniment: 上一轮最佳伴奏
            candidate_index: 当前候选索引，用于增强多样性
        
        Returns:
            REMI 格式的伴奏 token 序列
        """
        system_prompt = """你是一位专业的编曲家。请根据给定的旋律创作伴奏。

输出格式要求：使用 REMI (Revamped MIDI-derived) 事件序列格式，包含以下事件类型：
- Bar: 表示小节开始，格式为 "Bar_None"
- Position: 表示小节内位置，格式为 "Position_X"（X 为 0-15）
- Pitch: 表示音高，格式为 "Pitch_X"（X 为 MIDI 音高，如 60 表示 C4）
- Duration: 表示时值，格式为 "Duration_X"（X 为持续时间）

请确保：
1. 伴奏要与旋律和谐，注意和声进行
2. 节奏要配合旋律，避免冲突
3. 输出纯 REMI token 序列，不要有其他解释文字
4. 控制在指定的小节数内"""

        user_prompt = f"旋律 REMI 序列：\n{melody_tokens}\n\n"
        user_prompt += f"请为这段 {bars} 小节的旋律创作伴奏。"

        if existing_accompaniment:
            user_prompt += f"\n\n当前最优伴奏（请基于它继续改进，而不是完全照抄）：\n{existing_accompaniment}"
        
        if skills:
            user_prompt += f"\n\n参考经验：\n" + "\n".join(f"- {s}" for s in skills)
        
        if feedback:
            user_prompt += f"\n\n上一轮反馈（请针对改进）：\n{feedback}"

        if candidate_index is not None:
            user_prompt += (
                f"\n\n这是本轮第 {candidate_index + 1} 个候选。"
                "请与常规方案保持明显差异，给出一个独立可比较的伴奏版本。"
            )
        
        return self.chat(user_prompt, system_prompt=system_prompt)
    
    def reflect_and_summarize(self, feedback: str, skills: Optional[List[str]] = None) -> str:
        """
        反思错误并总结经验
        
        Args:
            feedback: 反馈报告
            skills: 现有经验库
        
        Returns:
            新总结的经验/技巧
        """
        system_prompt = """你是一位音乐理论专家。请分析编曲中的问题，并总结出一条简短的经验法则。

输出要求：
1. 输出一条具体的编曲经验或技巧（一句话）
2. 经验要具体可操作，不要过于抽象
3. 格式：直接输出经验，不要有其他文字

示例输出：
- 当旋律在高音区活跃时，伴奏应避免同时在相同音区竞争
- 和弦转换时注意声部连接，避免平行五度
- 快速旋律段落中，伴奏节奏应适当简化"""

        user_prompt = f"反馈报告：\n{feedback}\n\n"
        if skills:
            user_prompt += f"已有经验：\n" + "\n".join(f"- {s}" for s in skills) + "\n\n"
        user_prompt += "请总结一条新的编曲经验："
        
        return self.chat(user_prompt, system_prompt=system_prompt)

    def reflect_and_route(
        self,
        feedback: str,
        skills: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        """
        反思错误、总结经验，并判断问题归属
        
        Args:
            feedback: 反馈报告
            skills: 现有经验库
        
        Returns:
            {"skill": "经验", "target": "melody|accompaniment|both"}
        """
        system_prompt = """你是一位音乐理论专家。请分析问题并输出两行内容：

第一行：问题归属（只能是以下三个词之一）
- melody（问题主要在旋律）
- accompaniment（问题主要在伴奏）
- both（旋律和伴奏都有问题）

第二行：一条简短的编曲经验或技巧

输出格式示例：
accompaniment
当旋律在高音区活跃时，伴奏应避免同时在相同音区竞争

或：
melody
旋律应避免全程同节奏同音型，需依据和声节拍设计变化

或：
both
旋律与伴奏应避免同度同节奏演奏以明确主次"""

        user_prompt = f"反馈报告：\n{feedback}\n\n"
        if skills:
            user_prompt += f"已有经验：\n" + "\n".join(f"- {s}" for s in skills) + "\n\n"
        user_prompt += "请输出问题归属和经验："
        
        response = self.chat(user_prompt, system_prompt=system_prompt)
        
        # 解析响应
        lines = response.strip().split('\n')
        target = "accompaniment"  # 默认
        skill = ""
        
        for line in lines:
            line = line.strip().lower()
            if line in ["melody", "accompaniment", "both"]:
                target = line
            elif line and not line.startswith("-"):
                skill = line
        
        return {"skill": skill, "target": target}

    def analyze_candidates(
        self,
        melody_tokens: str,
        candidate_results: List[Dict[str, Any]],
        existing_skills: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        """
        分析多个伴奏候选的评分差异，总结经验并给出改进建议
        
        Args:
            melody_tokens: 旋律 REMI token 序列
            candidate_results: 候选结果列表，每个包含 {"index", "tokens", "score"}
            existing_skills: 已有的经验列表
        
        Returns:
            {"skill": "总结的经验", "suggestion": "具体改进建议"}
        """
        system_prompt = """你是一位资深音乐制作人。请分析以下伴奏候选的评分差异。

你需要：
1. 对比旋律和各候选伴奏的音乐特征
2. 分析为什么某些候选分数更高
3. 总结一条通用的编曲经验（简洁，一句话）
4. 给出下一轮的具体改进建议

分析维度：
- 音符密度：伴奏是否足够丰富
- 音高区域：伴奏与旋律是否在同一音区竞争
- 节奏配合：伴奏节奏是否与旋律互补
- 和声进行：和弦是否与旋律音协调

输出格式（严格按此格式）：
【经验】
<一条编曲经验，一句话>

【建议】
<针对当前旋律的具体改进建议，2-3句话>"""

        # 构建候选信息
        candidates_info = []
        for c in sorted(candidate_results, key=lambda x: x["score"], reverse=True):
            candidates_info.append(
                f"候选 {c['index']} | 分数: {c['score']:.4f}\n"
                f"伴奏: {c['tokens'][:500]}{'...' if len(c['tokens']) > 500 else ''}"
            )
        
        user_prompt = f"【旋律 REMI】\n{melody_tokens[:800]}{'...' if len(melody_tokens) > 800 else ''}\n\n"
        user_prompt += "【候选伴奏及评分】\n" + "\n\n".join(candidates_info) + "\n\n"
        
        if existing_skills:
            user_prompt += "【已有经验】\n" + "\n".join(f"- {s}" for s in existing_skills[-5:]) + "\n\n"
        
        user_prompt += "请分析评分差异，输出经验和建议："
        
        response = self.chat(user_prompt, system_prompt=system_prompt)
        
        # 解析响应
        skill = ""
        suggestion = ""
        
        lines = response.strip().split('\n')
        current_section = None
        
        for line in lines:
            line = line.strip()
            if "【经验】" in line or "经验" in line[:5]:
                current_section = "skill"
                continue
            elif "【建议】" in line or "建议" in line[:5]:
                current_section = "suggestion"
                continue
            
            if current_section == "skill" and line:
                skill = line
            elif current_section == "suggestion" and line:
                if suggestion:
                    suggestion += " " + line
                else:
                    suggestion = line
        
        return {
            "skill": skill,
            "suggestion": suggestion,
        }
