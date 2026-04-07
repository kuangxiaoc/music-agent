# 多智能体协作符号音乐生成系统 - 工作流程

## 系统概述

基于 LangGraph 的多智能体协作系统，通过迭代生成、评分、反思的闭环机制，为固定旋律生成高质量伴奏。

### 核心目标

- 为给定的旋律片段生成匹配度高的伴奏
- 通过反思机制沉淀编曲经验，逐步提升生成质量
- 确保最终输出为历史最高分候选（Global Best）

---

## 完整工作流程

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           初始化阶段                                          │
└─────────────────────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│  1. Melody Agent - 加载旋律片段                                            │
│     ├── 从指定文件或示例库随机选择旋律                                       │
│     ├── 截取 8 小节片段（可指定起始小节）                                   │
│     ├── 提取旋律 tempo（BPM）                                               │
│     ├── 转换为 REMI token 格式                                              │
│     └── 输出: melody_tokens, melody_midi_path, melody_tempo                  │
└─────────────────────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                        迭代循环（多轮）                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │  2. Arranger Agent - 生成伴奏候选                                    │  │
│  │     ├── 输入: melody_tokens, melody_tempo, improvement_suggestion    │  │
│  │     ├── 使用 LLM 生成 3 个伴奏候选                                    │  │
│  │     ├── 伴奏使用旋律的 tempo                                          │  │
│  │     ├── 每个候选采用不同策略（保守/平衡/探索）                         │  │
│  │     └── 输出: candidate_results [{index, tokens, midi_path}]         │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                                  ↓                                           │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │  3. Critic Agent - 评分与排序                                        │  │
│  │     ├── 输入: melody_midi_path, candidate_results                     │  │
│  │     ├── 使用神经网络评分器对每个候选打分                               │  │
│  │     ├── 按分数排序，选出本轮最佳                                      │  │
│  │     ├── 更新 Global Best（保留历史最高分）                            │  │
│  │     └── 输出: round_best, global_best, scores_sorted                  │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                                  ↓                                           │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │  4. Reflection Agent - 反思与知识沉淀                                │  │
│  │     ├── 输入: melody_tokens, candidate_results, global_best           │  │
│  │     ├── 对比高分与低分候选，分析差异                                  │  │
│  │     ├── 生成结构化改进计划:                                           │  │
│  │     │   ├── preserve: 要保留的要点                                    │  │
│  │     │   ├── adjust: 要调整的要点                                      │  │
│  │     │   ├── avoid: 要避免的错误                                      │  │
│  │     │   └── evidence: 基于分数差异的证据                              │  │
│  │     ├── 提取可迁移的编曲经验 skill                                   │  │
│  │     ├── 生成具体改进建议 suggestion                                   │  │
│  │     ├── 沉淀经验到知识库 skill_library                                │  │
│  │     └── 输出: skill, suggestion, improvement_plan, skill_library      │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                                  ↓                                           │
│                    ┌─────────────────┐                                     │
│                    │ 达到最大轮数？  │                                     │
│                    └────────┬────────┘                                     │
│                              │                                             │
│                    ┌─────────┴─────────┐                                   │
│                    │                   │                                   │
│                    ▼                   ▼                                   │
│               [继续]              [结束]                                    │
│                    │                   │                                   │
│                    └───────────────────┘                                   │
│                                        ↓                                   │
└─────────────────────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                           输出阶段                                            │
│     ├── 最终输出: Global Best 伴奏（历史最高分）                             │
│     ├── 合并 MIDI: melody + global_best_accompaniment                        │
│     ├── 生成 history.json: 完整执行记录                                      │
│     └── 更新知识库: memory/skill_library.json                                │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 数据流动详解

### State（全局状态）

```python
{
  # 输入
  "prompt": "为这段旋律写一个明快的流行风格伴奏",
  "bars": 8,
  
  # 旋律信息
  "melody_tokens": "Bar_None Position_0 Pitch_60...",
  "melody_midi_path": "output/.../melody.mid",
  "melody_tempo": 62.0,
  "source_start_bar": 6,
  
  # 伴奏信息
  "acc_tokens": "当前最佳伴奏 REMI",
  "acc_midi_path": "当前最佳伴奏 MIDI",
  "candidate_results": [...],
  
  # 评分结果
  "current_score": -7.70,
  "global_best_result": {
    "tokens": "...",
    "midi_path": "...",
    "score": -7.70,
    "iteration": 1
  },
  
  # 反思与知识库
  "skill_library": ["经验1", "经验2", ...],
  "improvement_suggestion": "具体改进建议",
  "improvement_plan": {
    "preserve": ["要点1", "要点2"],
    "adjust": ["要点1"],
    "avoid": ["错误1"],
    "evidence": ["证据1"]
  },
  
  # 流程控制
  "iteration_count": 2,
  "max_iterations": 5,
  "num_candidates": 3
}
```

### 各 Agent 输入输出

| Agent | 输入 | 输出 | 工具 |
|-------|------|------|------|
| **Melody** | output_dir, bars, melody_file, start_bar | melody_tokens, melody_midi_path, melody_tempo | MelodyExcerptLoader, REMIConverter |
| **Arranger** | melody_tokens, melody_tempo, improvement_suggestion, improvement_plan, skill_library, global_best | candidate_results (3个候选) | LLMClient, REMIConverter |
| **Critic** | melody_midi_path, candidate_results | round_best, global_best, scores_sorted | ScorerWrapper |
| **Reflection** | melody_tokens, candidate_results, global_best | skill, suggestion, improvement_plan, skill_library | LLMClient, MemoryStore |

---

## 反思机制详解

### 当前反思机制

1. **对比分析**：对比本轮高分候选与低分候选
2. **结构化输出**：
   - `preserve`: 下一轮必须保留的特征
   - `adjust`: 下一轮需要调整的地方
   - `avoid`: 下一轮要避免的错误
   - `evidence`: 基于分数差异的证据
3. **经验沉淀**：提取可迁移的编曲规则存入知识库
4. **建议生成**：生成具体的改写建议

### 知识库作用

```json
// memory/skill_library.json
[
  "伴奏编制应遵循'低陪中高'原则，确保和声层不干扰主旋律的线条清晰度。",
  "当旋律位于高频区时，伴奏应主动下沉至低频段并保持较宽的音程跨度...",
  "伴奏应在显著低于旋律的频段提供连续的节奏律动，通过疏密互补填补旋律长音处的留白...",
  ...
]
```

### Global Best 机制

- 每轮 Critic 后比较当前轮最佳与历史最佳
- 如果当前轮分数更高，更新 Global Best
- 最终输出始终是 Global Best，保证质量不退化

---

## 当前存在的问题

### 1. 知识库作用域混淆

- **问题**：每次运行将局部经验写入全局知识库
- **风险**：单次 8 小节片段的特定经验污染后续所有任务
- **影响**：无法区分"本轮学习"与"历史残留"

### 2. 反思输出定位不清

- **问题**：混合了局部建议和全局规律
- **风险**：局部修复策略被误当成稳定规则
- **影响**：知识库像"对话备忘录"而非可复用原则

### 3. 缺乏规则晋升机制

- **问题**：知识进入长期记忆没有"跨样本验证"门槛
- **风险**：无法区分偶然特征和稳定模式
- **影响**：无法做干净的实验对比

### 4. MIDI 对齐问题

- 旋律与伴奏长度不一致
- 合并时丢失 tempo / 拍号信息
- 导致小节线不对齐

---

## 改进方向

### 短期改进

1. **知识库作用域**：默认只维护运行内记忆，全局记忆改为显式开关
2. **反思输出拆分**：
   - `local_improvement_plan`: 面向本次片段
   - `general_skill`: 可迁移规则
3. **MIDI 对齐修复**：保留末尾空小节，继承 tempo/拍号

### 中期改进

1. **规则晋升机制**：建立规则评分/计数系统
2. **跨样本验证**：只有多次重复命中的规则进入全局库
3. **实验对比支持**：支持无反馈/有反馈无记忆/全局记忆等多种模式

---

## 输出示例

### history.json 结构

```json
{
  "summary": {
    "prompt": "为这段旋律写一个明快的流行风格伴奏",
    "bars": 8,
    "final_score": -7.70,
    "iteration_count": 2,
    "skill_library": [...]
  },
  "melody": {
    "source_file": "...",
    "start_bar": 6,
    "tempo": 62.0,
    "midi_path": "...",
    "tokens_preview": "Bar_None Position_0 Pitch_60..."
  },
  "workflow": [
    {
      "iteration": 0,
      "stage": "arranger",
      "input": {...},
      "output": {...}
    },
    {
      "iteration": 0,
      "stage": "critic",
      "input": {...},
      "output": {
        "scores": [...],
        "global_best_score": -7.70,
        "is_new_global_best": true
      }
    },
    {
      "iteration": 1,
      "stage": "reflection",
      "input": {...},
      "output": {
        "skill": "伴奏应严格控制在显著低于旋律的频段内...",
        "plan": {
          "preserve": [...],
          "adjust": [...],
          "avoid": [...],
          "evidence": [...]
        }
      }
    }
  ],
  "final_output": {
    "melody_midi": "...",
    "accompaniment_midi": "...",
    "combined_midi": "..."
  }
}
```

---

## 总结

当前系统实现了基本的迭代反思机制，通过 Arranger-Critic-Reflection 闭环逐步优化伴奏质量，并通过 Global Best 确保最终输出为历史最佳。

核心创新点：
1. 多候选对比评分
2. 结构化反思输出
3. Global Best 质量保证
4. 知识经验沉淀

关键改进方向：
1. 知识库作用域清晰化
2. 规则晋升机制建立
3. MIDI 表示层修复
4. 实验对比能力增强