# 多智能体协作符号音乐创作系统

## 项目概述

本项目实现了一个基于大语言模型（LLM）和多智能体协作的符号音乐创作系统。系统采用 LangGraph 框架构建多智能体工作流，通过迭代优化的方式生成旋律与伴奏，并利用深度学习评分模型进行质量评估。

## 系统架构

### 核心智能体

| 智能体 | 职责 |
|--------|------|
| **Melody Agent** | 根据用户提示生成或修改旋律 |
| **Arranger Agent** | 为旋律编配伴奏 |
| **Critic Agent** | 评估旋律-伴奏匹配度，定位问题小节 |
| **Reflection Agent** | 分析问题，总结经验，判断问题归属 |

### 工作流程

```
用户提示 → [Melody] → [Arranger] → [Critic] → 达标?
                                              ↓
                                         不达标 → [Reflection] → [Router]
                                                                     ↓
                                              ┌────────────────────────┴────────────────────────┐
                                              ↓                                                 ↓
                                    问题在旋律/两者                                     问题在伴奏
                                              ↓                                                 ↓
                                    [Melody] → [Arranger]                              [Arranger]
                                              ↓                                                 ↓
                                        [Critic] ←─────────────────────────────────────────┘
```

### 技术栈

- **框架**: LangGraph（多智能体工作流编排）
- **LLM**: 通义千问（Qwen）兼容 OpenAI 格式
- **音乐表示**: REMI Token 格式
- **评分模型**: CNN-GRU 对比学习模型（已训练）
- **MIDI 处理**: pretty_midi, miditok

## 核心模块

### 1. 音乐生成

采用 REMI (Revamped MIDI-derived) 事件序列格式表示音乐：

```
Bar_None Position_0 Pitch_60 Velocity_80 Duration_8 Position_8 Pitch_64 ...
```

- `Bar`: 小节标记
- `Position`: 小节内位置 (0-15)
- `Pitch`: MIDI 音高 (0-127)
- `Velocity`: 力度
- `Duration`: 时值

### 2. 匹配度评分

使用预训练的 CNN-GRU 对比学习模型评估旋律与伴奏的匹配程度：

- 输入：旋律 MIDI + 伴奏 MIDI
- 输出：
  - `aggregated_score`: 总匹配分数
  - `prefix_delta_wrong`: 每小节增量贡献
  - `problem_bars`: 问题小节定位

### 3. 经验积累

系统维护持久化的经验库（`memory/skill_library.json`），在多次运行中持续积累编曲经验：

```json
[
  "当旋律在高音区活跃时，伴奏应避免同时在相同音区竞争",
  "和弦转换时注意声部连接，避免平行五度",
  "快速旋律段落中，伴奏节奏应适当简化"
]
```

## 输出结构

每次运行生成独立的输出目录：

```
output/20260403_153840_写一段欢快的C大调/
├── melody.mid              # 旋律 MIDI
├── accompaniment_iter0.mid # 伴奏（第0轮）
├── accompaniment_iter1.mid # 伴奏（第1轮，如有迭代）
├── final_combined.mid      # 合并版 MIDI（旋律+伴奏）
└── history.json            # 迭代历史记录
```

## 关键特性

1. **智能路由**: Reflection Agent 判断问题归属，自动选择修改旋律或伴奏
2. **迭代优化**: 通过评分-反思-修改循环持续提升质量
3. **经验积累**: 跨会话持久化编曲经验，持续学习
4. **问题定位**: 精确定位匹配度低的小节，针对性改进

## 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `SCORE_THRESHOLD` | 0.8 | 目标匹配分数阈值 |
| `MAX_ITERATIONS` | 5 | 最大迭代次数 |
| `WINDOW_BARS` | 8 | 评分窗口大小 |
| `PROBLEM_BAR_THRESHOLD` | 0.1 | 问题小节判定阈值 |

## 运行方式

```bash
# 安装依赖
pip install -r requirements.txt

# 配置 API Key（编辑 config.py）
LLM_API_KEY = "your-api-key"

# 运行
python main.py --prompt "写一段欢快的C大调旋律" --bars 8
```

## 项目结构

```
.
├── config.py                 # 配置文件
├── main.py                   # 主入口
├── requirements.txt          # 依赖
├── memory/
│   └── skill_library.json    # 经验库
├── output/                   # 输出目录
├── src/
│   ├── state.py              # 状态定义
│   ├── graph.py              # LangGraph 工作流
│   ├── nodes/                # 智能体节点
│   │   ├── melody_agent.py
│   │   ├── arranger_agent.py
│   │   ├── critic_agent.py
│   │   └── reflection_agent.py
│   └── tools/                # 工具模块
│       ├── llm_client.py
│       ├── midi_converter.py
│       ├── scorer_wrapper.py
│       ├── feedback_generator.py
│       └── memory_store.py
└── student_match_scorer/     # 评分模型
    ├── checkpoints/
    └── mel_acc_student/
```

## 论文贡献点

1. **架构创新**: 提出基于 LangGraph 的多智能体音乐创作框架，实现生成-评估-反思的闭环优化
2. **智能路由**: 设计问题归属判断机制，支持旋律和伴奏的协同迭代
3. **经验积累**: 实现跨会话的编曲经验持久化与复用
4. **实验可追溯**: 完整记录迭代历史，支持消融实验和可视化分析
