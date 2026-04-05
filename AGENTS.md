# AGENTS.md - 项目上下文指南

本文档为 AI 助手提供项目上下文，帮助理解代码结构和开发规范。

## 项目概述

**多智能体协作符号音乐创作系统** - 一个基于 LangGraph 的多智能体系统，用于为固定旋律生成伴奏。系统通过迭代生成多个候选伴奏，使用神经网络评分器评估匹配度，并通过反思机制沉淀编曲经验，逐步优化伴奏质量。

### 核心技术栈

- **LangGraph**: 工作流编排框架，定义多智能体协作流程
- **LangChain + OpenAI 兼容 API**: LLM 调用层（默认使用通义千问 Qwen）
- **REMI Token 格式**: 音乐符号表示，用于 LLM 输出和 MIDI 转换
- **PyTorch**: 评分模型推理
- **pretty_midi**: MIDI 文件处理

### 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                     MusicStudio (LangGraph)                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌────────────┐   ┌────────────┐   ┌────────────┐             │
│  │ MelodyAgent│──▶│ArrangerAgent│──▶│ CriticAgent│             │
│  │ (加载旋律)  │   │ (生成伴奏)   │   │ (评分排序)  │             │
│  └────────────┘   └────────────┘   └────────────┘             │
│                                            │                    │
│                                            ▼                    │
│                                    ┌────────────────┐          │
│                                    │ReflectionAgent │◀──┐      │
│                                    │ (分析+沉淀)     │   │      │
│                                    └───────┬────────┘   │      │
│                                            │            │      │
│                     ┌──────────────────────┼────────────┘      │
│                     │                      ▼                    │
│                     │            ┌────────────────┐            │
│                     │            │  KnowledgeBase │            │
│                     │            │ (skill_library)│            │
│                     │            └────────────────┘            │
│                     │                                           │
│                     └────────▶ (迭代直到最大轮数)                │
└─────────────────────────────────────────────────────────────────┘
```

### 工作流程

```
Melody → Arranger → Critic → Reflection → (循环)
                              ↓
                        ┌─────────────┐
                        │ 分析候选差异 │
                        │ 沉淀经验     │ → skill_library.json
                        │ 生成建议     │ → 下一轮 Arranger
                        └─────────────┘
```

## 目录结构

```
.
├── config.py              # 全局配置（LLM、评分器、MIDI、知识库参数）
├── main.py                # CLI 入口，参数解析
├── requirements.txt       # Python 依赖
│
├── src/
│   ├── graph.py           # LangGraph 工作流定义
│   ├── state.py           # 状态类型定义 (MusicStudioState)
│   │
│   ├── nodes/             # 智能体节点
│   │   ├── melody_agent.py     # 加载/截取旋律片段
│   │   ├── arranger_agent.py   # 调用 LLM 生成伴奏候选
│   │   ├── critic_agent.py     # 评分 + 排序
│   │   └── reflection_agent.py # 分析差异 + 沉淀经验 + 生成建议
│   │
│   └── tools/             # 工具模块
│       ├── llm_client.py       # LLM 封装（OpenAI 兼容）
│       ├── midi_converter.py   # REMI ↔ MIDI 转换
│       ├── scorer_wrapper.py   # 评分器封装
│       ├── feedback_generator.py  # 反馈报告生成
│       ├── melody_loader.py    # 旋律文件加载
│       └── memory_store.py     # 知识库持久化
│
├── student_match_scorer/  # 独立评分器子模块
│   ├── mel_acc_student/   # 评分模型代码
│   ├── checkpoints/       # 模型权重 (best_model.pth)
│   └── examples/          # 示例 MIDI 文件
│
├── melody_example/        # 旋律素材库
├── output/                # 运行输出目录
└── memory/                # 知识库存储
    └── skill_library.json # 编曲经验库
```

## 构建与运行

### 安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate  # Linux/macOS

# 安装依赖
pip install -r requirements.txt
```

### 配置 API Key

编辑 `config.py` 或设置环境变量：

```python
# config.py
LLM_API_KEY = "your-api-key-here"
```

```bash
# 或使用环境变量
export OPENAI_API_KEY="your-api-key-here"
```

### 运行命令

```bash
# 默认运行（从 melody_example 随机选择旋律）
python main.py

# 指定伴奏风格
python main.py --prompt "写一个爵士风格的钢琴伴奏"

# 指定旋律文件和起始小节
python main.py --melody-file melody_example/song244_melody_only.mid --start-bar 0

# 调整候选数和迭代轮数
python main.py --num-candidates 3 --max-iterations 5
```

### CLI 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--prompt` | `为这段旋律写一个明快的流行风格伴奏` | 伴奏创作提示 |
| `--bars` | `8` | 小节数 |
| `--melody-file` | 空 | 旋律 MIDI 文件路径 |
| `--start-bar` | `-1` | 起始小节（-1 表示随机） |
| `--num-candidates` | `3` | 每轮候选数 |
| `--max-iterations` | `5` | 最大迭代轮数 |

## 核心概念

### REMI Token 格式

LLM 输出的音乐表示格式：

```
Bar_None Position_0 Pitch_60 Duration_8 Position_8 Pitch_64 Duration_8 ...
```

| Token | 格式 | 说明 |
|-------|------|------|
| `Bar_None` | `Bar_None` | 小节开始标记 |
| `Position_X` | `Position_0` ~ `Position_15` | 小节内位置（16 步） |
| `Pitch_X` | `Pitch_60` (MIDI 音高) | 音符音高 |
| `Duration_X` | `Duration_8` (步数) | 音符时值 |

**注意**: 当前协议不包含 `Velocity`，MIDI 转换时使用默认力度 80。

### 评分机制

评分器 (`student_match_scorer`) 输出：

- `aggregated_score`: 总分，用于候选排序
- `prefix_delta_wrong`: 每小节增量分数（仅供参考）
- `problem_bars`: 问题小节索引（仅供参考）

**重要**: 分数主要用于候选间**相对比较**，不作为绝对评级标准。

### 反思与知识库

**Reflection Agent** 职责：

1. **分析候选差异** - 对比旋律和高/低分候选伴奏
2. **沉淀经验** - 总结通用编曲技巧，存入 `skill_library.json`
3. **生成建议** - 给下一轮 Arranger 具体改进方向

**知识库结构** (`memory/skill_library.json`):

```json
[
  "伴奏音符密度应与旋律活跃度匹配",
  "旋律在高音区时，伴奏应在低音区铺底",
  "伴奏应在低于旋律的频段提供连续节奏律动"
]
```

### 工作流状态 (MusicStudioState)

核心状态字段：

```python
class MusicStudioState(TypedDict):
    # 输入
    prompt: str                    # 伴奏提示
    
    # 生成内容
    melody_tokens: str             # 旋律 REMI 序列
    acc_tokens: str                # 当前最佳伴奏 REMI 序列
    melody_midi_path: str          # 旋律 MIDI 路径
    acc_midi_path: str             # 伴奏 MIDI 路径
    melody_tempo: float            # 旋律的 tempo (BPM)
    candidate_results: List[Dict]  # 当前轮候选评分结果
    
    # 评分结果
    current_score: float           # 当前最佳分数
    
    # 反思与知识库
    skill_library: List[str]       # 编曲经验知识库
    skill: str                     # 本轮总结的经验
    improvement_suggestion: str    # 给下一轮的改进建议
    
    # 流程控制
    iteration_count: int           # 当前迭代次数
    max_iterations: int            # 最大迭代次数
    num_candidates: int            # 每轮候选数
    
    # 历史记录
    history: List[Dict]            # 迭代历史记录
```

## 开发规范

### 代码风格

- 使用 Python 类型注解 (`TypedDict`, `Optional`, `List` 等)
- 模块路径处理：使用 `sys.path.insert(0, ...)` 确保导入正确
- 延迟初始化：LLM 客户端、评分器等使用全局变量 + 懒加载

### 模块依赖关系

```
main.py
    └── src/graph.py (MusicStudio)
            ├── src/state.py (状态定义)
            └── src/nodes/
                    ├── melody_agent.py
                    │       └── src/tools/melody_loader.py
                    │               └── src/tools/midi_converter.py
                    ├── arranger_agent.py
                    │       ├── src/tools/llm_client.py
                    │       └── src/tools/midi_converter.py
                    ├── critic_agent.py
                    │       └── src/tools/scorer_wrapper.py
                    │               └── student_match_scorer/
                    └── reflection_agent.py
                            ├── src/tools/llm_client.py
                            └── src/tools/memory_store.py
```

### 添加新 Agent

1. 在 `src/nodes/` 创建新模块
2. 定义节点函数，接收 `state: Dict[str, Any]`，返回状态更新字典
3. 在 `src/graph.py` 中注册节点和边
4. 如需新状态字段，更新 `src/state.py`

### 配置修改

所有关键配置集中在 `config.py`：

```python
# LLM 配置
LLM_MODEL = "qwen3.5-flash"
LLM_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
LLM_TEMPERATURE = 0.7

# 评分配置
MAX_ITERATIONS = 5
WINDOW_BARS = 8

# MIDI 配置
DEFAULT_TEMPO = 120
STEPS_PER_BAR = 16

# 知识库配置
MEMORY_DIR = "memory"
SKILL_LIBRARY_FILE = "skill_library.json"
```

## 输出文件结构

每次运行创建独立输出目录：

```
output/<timestamp>_<prompt>/
├── melody.mid              # 旋律片段
├── candidate_r0_c0.mid     # 第 0 轮候选 0
├── candidate_r0_c1.mid     # 第 0 轮候选 1
├── ...
├── final_combined.mid      # 合并 MIDI
└── history.json            # 运行历史记录（含 skill_library）
```

## 已修复问题

1. **小节数计算错误**: `_infer_total_bars` 返回 9 而非 8（已修复）
2. **Tempo 不匹配**: 伴奏现在使用旋律的 tempo，合并时长一致

## 相关文档

- [README.md](./README.md) - 项目使用说明
- [student_match_scorer/README.md](./student_match_scorer/README.md) - 评分器详细文档