"""
LLM 客户端封装
使用 OpenAI 兼容格式调用 Qwen 等模型
"""

import json
import os
import re
from typing import Optional, List, Dict, Any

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
        candidate_strategy: Optional[str] = None,
        improvement_plan: Optional[Dict[str, Any]] = None,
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
4. 控制在指定的小节数内
5. 如果提供了当前最优伴奏与改进计划，请优先保留已经被评分证明有效的结构，只做必要改动"""

        user_prompt = f"旋律 REMI 序列：\n{melody_tokens}\n\n"
        user_prompt += f"请为这段 {bars} 小节的旋律创作伴奏。"

        if existing_accompaniment:
            user_prompt += (
                "\n\n当前历史最优伴奏（请以它为基础微调，优先保留已被评分证明有效的节奏骨架、"
                f"音区关系和与旋律的呼应位置）：\n{existing_accompaniment}"
            )
        
        if skills:
            user_prompt += f"\n\n参考经验：\n" + "\n".join(f"- {s}" for s in skills)
        
        plan_text = self._format_improvement_plan(improvement_plan)
        if plan_text:
            user_prompt += f"\n\n结构化改进计划：\n{plan_text}"

        if feedback:
            user_prompt += f"\n\n上一轮反馈（请针对改进）：\n{feedback}"

        if candidate_index is not None and candidate_strategy:
            user_prompt += f"\n\n这是本轮第 {candidate_index + 1} 个候选，策略为：{candidate_strategy}。"

        strategy_instructions = {
            "conservative": (
                "尽量保留当前历史最优伴奏的整体结构，只在少数明显问题位置做局部修正。"
                "不要为了制造差异而推翻已经高分的设计。"
            ),
            "balanced": (
                "保留当前历史最优伴奏的核心方向，同时对和声连接、节奏呼应和局部音区做中等幅度优化。"
            ),
            "exploratory": (
                "可以做更大胆的重写，但仍需保留当前历史最优伴奏中已经验证有效的主干关系，"
                "不要完全脱离它。"
            ),
        }
        if candidate_strategy in strategy_instructions:
            user_prompt += f"\n{strategy_instructions[candidate_strategy]}"
        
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
        global_best_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        分析多个伴奏候选的评分差异，总结经验并给出改进建议
        
        Args:
            melody_tokens: 旋律 REMI token 序列
            candidate_results: 候选结果列表，每个包含 {"index", "tokens", "score"}
            existing_skills: 已有的经验列表
        
        Returns:
            {
                "skill": "总结的经验",
                "suggestion": "给下一轮的文字建议",
                "plan": {
                    "preserve": [...],
                    "adjust": [...],
                    "avoid": [...],
                    "evidence": [...]
                }
            }
        """
        system_prompt = """你是一位资深音乐制作人和实验分析员。请根据旋律、候选伴奏和评分结果，提炼真正能帮助下一轮提高分数的改写计划。

你的目标不是输出泛泛的音乐理论，而是回答：
1. 当前最高分样本到底哪些地方值得保留。
2. 与低分样本相比，哪些具体差异更可能影响评分。
3. 下一轮应怎样在保留高分特征的前提下继续优化。

请严格输出 JSON 对象，不要输出任何额外文字，格式如下：
{
  "skill": "一句泛化的、可跨歌曲复用的编曲经验，不包含任何具体 MIDI 音高值或小节号",
  "preserve": ["下一轮必须保留的要点1", "要点2"],
  "adjust": ["下一轮优先调整的点1", "点2"],
  "avoid": ["下一轮要避免的错误1", "错误2"],
  "evidence": ["基于分数差异的证据1", "证据2"],
  "suggestion": "2到4句的具体改写建议，可以包含具体音高/小节信息（这是给当前轮次使用的局部建议）"
}

关于 skill 字段的严格要求：
- 必须是泛化规律，不包含具体 MIDI 音高数值（如"Pitch_60""MIDI 50-60"等）
- 不包含具体小节号（如"第5小节""Bar 3"等）
- 必须是跨歌曲可复用的经验，而非本次运行的局部观察
- 长度控制在 50 字以内
- 正确示例："伴奏音区应整体低于旋律，避免在旋律活跃段落与之竞争音域"
- 错误示例："第5小节伴奏应降到 MIDI 50 以下"（含具体小节号和音高值）

要求：
- 如果历史最优样本比分当前轮所有候选都高，优先解释为什么应继续沿用历史最优样本。
- `preserve` / `adjust` / `avoid` / `evidence` 至少各写 1 条。
- 不要写空字符串，不要只写"注意和声""注意音区"这种泛化表述。"""

        # 构建候选信息
        candidates_info = []
        for c in sorted(candidate_results, key=lambda x: x["score"], reverse=True):
            candidates_info.append(
                f"候选 {c['index']} | 分数: {c['score']:.4f}\n"
                f"problem_bars: {c.get('problem_bars', [])}\n"
                f"prefix_delta_wrong: {[round(value, 4) for value in c.get('prefix_delta_wrong', [])[:8]]}\n"
                f"伴奏: {c['tokens'][:500]}{'...' if len(c['tokens']) > 500 else ''}"
            )
        
        user_prompt = f"【旋律 REMI】\n{melody_tokens[:800]}{'...' if len(melody_tokens) > 800 else ''}\n\n"
        user_prompt += "【候选伴奏及评分】\n" + "\n\n".join(candidates_info) + "\n\n"

        if global_best_result:
            user_prompt += (
                "【历史最优伴奏】\n"
                f"分数: {global_best_result.get('score', 0.0):.4f}\n"
                f"来自第 {global_best_result.get('iteration', 0) + 1} 轮候选 {global_best_result.get('index', -1)}\n"
                f"problem_bars: {global_best_result.get('problem_bars', [])}\n"
                f"prefix_delta_wrong: {[round(value, 4) for value in global_best_result.get('prefix_delta_wrong', [])[:8]]}\n"
                f"伴奏: {str(global_best_result.get('tokens', ''))[:500]}\n\n"
            )
        
        if existing_skills:
            user_prompt += "【已有经验】\n" + "\n".join(f"- {s}" for s in existing_skills[-5:]) + "\n\n"
        
        user_prompt += "请分析评分差异，输出 JSON："
        
        response = self.chat(user_prompt, system_prompt=system_prompt)

        try:
            parsed = self._extract_json_block(response)
        except (ValueError, json.JSONDecodeError):
            parsed = {}

        skill = str(parsed.get("skill", "")).strip()
        preserve = self._string_list(parsed.get("preserve"))
        adjust = self._string_list(parsed.get("adjust"))
        avoid = self._string_list(parsed.get("avoid"))
        evidence = self._string_list(parsed.get("evidence"))
        suggestion = str(parsed.get("suggestion", "")).strip()

        if not suggestion:
            suggestion_parts: List[str] = []
            if preserve:
                suggestion_parts.append("保留：" + "；".join(preserve[:2]))
            if adjust:
                suggestion_parts.append("调整：" + "；".join(adjust[:2]))
            if avoid:
                suggestion_parts.append("避免：" + "；".join(avoid[:2]))
            suggestion = "。".join(suggestion_parts)

        if not skill:
            best_score = max((c.get("score", float("-inf")) for c in candidate_results), default=float("-inf"))
            skill = f"优先保留评分 {best_score:.4f} 候选中已验证有效的音区与节奏关系，再做局部修正。"

        return {
            "skill": skill,
            "suggestion": suggestion,
            "plan": {
                "preserve": preserve,
                "adjust": adjust,
                "avoid": avoid,
                "evidence": evidence,
            },
        }
