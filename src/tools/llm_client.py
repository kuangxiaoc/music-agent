"""
LLM 客户端封装
使用 OpenAI 兼容格式调用 Qwen 等模型
"""

import json
import os
import re
import time
from typing import Optional, List, Dict, Any
from collections import deque

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config


class RateLimiter:
    """简单的速率限制器"""
    
    def __init__(self, max_calls: int, period: float = 60.0):
        self.max_calls = max_calls
        self.period = period
        self.calls = deque()
    
    def wait_if_needed(self):
        """如果需要，等待直到可以继续调用"""
        now = time.time()
        
        # 移除过期的调用记录
        while self.calls and now - self.calls[0] >= self.period:
            self.calls.popleft()
        
        # 如果达到限制，等待
        if len(self.calls) >= self.max_calls:
            wait_time = self.period - (now - self.calls[0])
            if wait_time > 0:
                print(f"[Rate Limiter] 达到速率限制，等待 {wait_time:.1f} 秒...")
                time.sleep(wait_time)
        
        # 记录本次调用
        self.calls.append(time.time())


# 全局速率限制器
_rate_limiter = None


def _get_rate_limiter() -> Optional[RateLimiter]:
    """获取速率限制器"""
    global _rate_limiter
    if _rate_limiter is None:
        if config.LLM_PROVIDER == "dmxapi":
            _rate_limiter = RateLimiter(max_calls=config.DMXAPI_RATE_LIMIT, period=60.0)
        elif config.LLM_PROVIDER == "bigmodel":
            _rate_limiter = RateLimiter(max_calls=config.BIGMODEL_RATE_LIMIT, period=60.0)
    return _rate_limiter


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
        
        # 速率限制检查
        limiter = _get_rate_limiter()
        if limiter:
            limiter.wait_if_needed()
        
        response = self.client.invoke(messages)
        return response.content

    def _extract_json_block(self, text: str) -> Dict[str, Any]:
        """
        尝试从模型输出中提取 JSON 对象。
        """
        fenced_match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.S)
        if fenced_match:
            return json.loads(fenced_match.group(1))

        object_match = re.search(r"(\{.*\})", text, re.S)
        if object_match:
            return json.loads(object_match.group(1))

        raise ValueError("模型输出中未找到可解析的 JSON 对象")

    def _string_list(self, value: Any) -> List[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    def _format_improvement_plan(self, plan: Optional[Dict[str, Any]]) -> str:
        """
        将结构化改进计划格式化为给生成器看的文本。
        """
        if not plan:
            return ""

        lines: List[str] = []
        preserve = self._string_list(plan.get("preserve"))
        adjust = self._string_list(plan.get("adjust"))
        avoid = self._string_list(plan.get("avoid"))
        evidence = self._string_list(plan.get("evidence"))

        if preserve:
            lines.append("保留要点：")
            lines.extend(f"- {item}" for item in preserve[:3])
        if adjust:
            lines.append("调整要点：")
            lines.extend(f"- {item}" for item in adjust[:3])
        if avoid:
            lines.append("避免事项：")
            lines.extend(f"- {item}" for item in avoid[:3])
        if evidence:
            lines.append("评分证据：")
            lines.extend(f"- {item}" for item in evidence[:3])

        return "\n".join(lines)
    
    def generate_melody(self, prompt: str, bars: int = 8) -> str:
        """
        生成旋律 DSL 文本
        
        Args:
            prompt: 创作提示（如"写一段欢快的C大调旋律"）
            bars: 小节数
        
        Returns:
            DSL 格式的旋律文本
        """
        system_prompt = f"""你是一位专业的作曲家。请根据用户的要求创作旋律。

输出格式要求：使用小节文本格式，精确输出 {bars} 个小节。

格式规则：
- 每个小节以 "BAR N" 开始（N 为 1 到 {bars}）
- 小节内的位置用 "P0" 到 "P15" 表示（16分音符网格）
- 音符格式为 "音名/时值"，如 "C4/8" 表示 C4 音高，8 个 16 分音符时值
- 同一位置多个音符构成和弦，如 "P0: C3/8 E3/8 G3/8"
- 空小节写 "EMPTY"

示例输出：
BAR 1
P0: C4/8 E4/8
P8: G4/8

BAR 2
P0: A4/8
P8: G4/8

BAR 3
EMPTY

...（共 {bars} 个小节）

请确保：
1. 严格输出 {bars} 个小节，按顺序从 BAR 1 到 BAR {bars}
2. 音高范围：C2 到 C6
3. 时值范围：1 到 16
4. 音符不能跨小节
5. 不要输出 Markdown 代码 fences
6. 不要输出任何解释文字"""
        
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
            existing_melody: 现有旋律 DSL 文本
            feedback: 反馈报告
            bars: 小节数
        
        Returns:
            修改后的旋律 DSL 文本
        """
        system_prompt = f"""你是一位专业的作曲家。请根据反馈修改现有旋律。

输出格式要求：使用小节文本格式，精确输出 {bars} 个小节。

格式规则：
- 每个小节以 "BAR N" 开始（N 为 1 到 {bars}）
- 小节内的位置用 "P0" 到 "P15" 表示
- 音符格式为 "音名/时值"，如 "C4/8"
- 同一位置多个音符构成和弦
- 空小节写 "EMPTY"

请确保：
1. 严格输出 {bars} 个小节
2. 针对反馈中指出的问题进行改进
3. 保持旋律整体风格和调性
4. 不要输出 Markdown 代码 fences"""

        user_prompt = f"原始要求：{prompt}\n\n"
        user_prompt += f"现有旋律：\n{existing_melody}\n\n"
        user_prompt += f"反馈（请针对修改）：\n{feedback}\n\n"
        user_prompt += f"请修改这段 {bars} 小节的旋律："
        
        return self.chat(user_prompt, system_prompt=system_prompt)
    
    def generate_accompaniment(
        self,
        melody_dsl: str,
        scorer_preferences: Optional[str] = None,
        bars: int = 8,
    ) -> str:
        """
        生成伴奏 DSL 文本

        Args:
            melody_dsl: 旋律的 DSL 文本
            scorer_preferences: 从评分差异中学到的评分器偏好
            bars: 小节数

        Returns:
            DSL 格式的伴奏文本
        """
        system_prompt = f"""你是一位专业的编曲家。请根据给定的旋律创作伴奏。

输出格式：
- 严格输出 {bars} 个小节，格式 "BAR N"（N 从 1 到 {bars}）
- 小节内位置用 "P0" ~ "P15"（16分音符网格）
- 音符格式 "音名/时值"，如 "C3/8" 表示 C3 音高，8个16分音符时值
- 同一位置多个音符构成和弦，如 "P0: C3/8 E3/8 G3/8"
- 空小节写 "EMPTY"

约束：
1. 音高范围 C2 ~ C6
2. 时值 1 ~ 16
3. 音符不跨小节
4. 不要输出 Markdown 代码 fences"""

        user_prompt = f"旋律：\n{melody_dsl}\n\n"
        user_prompt += f"请为这段 {bars} 小节的旋律创作伴奏。"

        if scorer_preferences:
            user_prompt += f"\n\n评分器偏好（从上一轮学习）：{scorer_preferences}"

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
        melody_dsl: str,
        candidate_results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        分析多个伴奏候选的评分差异，提取评分器偏好

        Args:
            melody_dsl: 旋律 DSL 文本
            candidate_results: 候选结果列表，每个包含 {"index", "tokens", "score"}

        Returns:
            {
                "scorer_preferences": "评分器倾向于给XX特征的伴奏打高分",
                "contrast_insight": "高分与低分候选的关键差异",
            }
        """
        system_prompt = """你是一位资深音乐制作人。请分析候选伴奏的评分差异，提取评分器的偏好规律。

你的目标是回答：
1. 评分器（PairMatchScorer）给高分伴奏赋予了哪些特征？
2. 与低分伴奏相比，哪些差异最可能影响评分？
3. 这些偏好规律如何指导下一次生成？

请严格输出 JSON 对象，不要输出任何额外文字，格式如下：
{
  "scorer_preferences": "评分器倾向于给XX特征的伴奏打高分（如：低音区、节奏稀疏、与旋律形成对比等）",
  "contrast_insight": "高分候选与低分候选的关键差异是XX（具体描述差异特征）"
}

要求：
- 不要泛泛而谈"注意和声""注意音区"，要具体描述评分器实际偏好的特征
- 基于给定的评分差异和伴奏内容进行分析
- 优先关注评分差异最大的候选对（最高分 vs 最低分）"""

        # 构建候选信息（按分数排序）
        sorted_candidates = sorted(candidate_results, key=lambda x: x["score"], reverse=True)
        candidates_info = []
        for c in sorted_candidates:
            candidates_info.append(
                f"候选 {c['index']} | 分数: {c['score']:.4f}\n"
                f"伴奏:\n{c['tokens'][:400]}"
            )

        user_prompt = f"【旋律】\n{melody_dsl[:600]}\n\n"
        user_prompt += "【候选伴奏及评分】\n" + "\n---\n".join(candidates_info) + "\n\n"
        user_prompt += "请分析评分差异，输出评分器偏好 JSON："

        response = self.chat(user_prompt, system_prompt=system_prompt)

        try:
            parsed = self._extract_json_block(response)
        except (ValueError, json.JSONDecodeError):
            parsed = {}

        scorer_preferences = str(parsed.get("scorer_preferences", "")).strip()
        contrast_insight = str(parsed.get("contrast_insight", "")).strip()

        # 默认值
        if not scorer_preferences:
            best = sorted_candidates[0] if sorted_candidates else None
            worst = sorted_candidates[-1] if sorted_candidates else None
            if best and worst:
                scorer_preferences = f"评分器给候选{best['index']}（{best['score']:.4f}）打高分，给候选{worst['index']}（{worst['score']:.4f}）打低分。"
            else:
                scorer_preferences = "请自由探索不同的伴奏风格。"

        if not contrast_insight:
            contrast_insight = "高分与低分伴奏在和声密度、音区分布或节奏复杂度上可能存在差异。"

        return {
            "scorer_preferences": scorer_preferences,
            "contrast_insight": contrast_insight,
        }
