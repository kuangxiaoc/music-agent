# AGENTS.md - 项目上下文指南

本文档为 AI 助手提供项目上下文，帮助理解代码结构和开发规范。

## 项目概述

**多智能体协作符号音乐创作系统** - 一个基于 LangGraph 的多智能体系统，用于为固定旋律生成伴奏。系统通过迭代生成多个候选伴奏，使用神经网络评分器评估匹配度，并通过反思机制分析高低分差异，为下一轮生成提供定向改写计划。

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
                        │ 生成结构化计划│ → 下一轮 Arranger
                        │ 候选比较证据 │
                        └─────────────┘
```

### 当前实现状态

- 当前默认流程包含 `Reflection Agent`，不是旧实验代码分支
- `Critic Agent` 现在会保留 `global_best_result`，后续轮次若变差，不会覆盖历史最优
- `Arranger Agent` 现在使用三类候选策略：
  - `conservative`: 围绕历史最优做最小改动
  - `balanced`: 在保留主干的基础上做中等幅度优化
  - `exploratory`: 更大胆改写，但仍不能完全脱离历史最优
- `Reflection Agent` 当前会输出：
  - `skill`: 一条经验
  - `improvement_suggestion`: 下一轮文字建议
  - `improvement_plan`: 结构化计划，包含 `preserve / adjust / avoid / evidence`

### 当前已知限制

- 当前知识库仍默认写入全局 `memory/skill_library.json`
  - 这会导致单次运行的局部经验污染后续任务
  - 该行为已被确认不适合作为默认实验设置
- 当前旋律切片、REMI 转换与合并 MIDI 之间仍存在“末尾空小节丢失”问题
  - 可能导致旋律和伴奏在合并后小节数不一致
  - `final_combined.mid` 还存在 tempo / 拍号继承不完整问题
- 已整理出的待办见 [TODO_ISSUES.md](./TODO_ISSUES.md)

## 目录结构

```
.
├── config.py              # 全局配置（LLM、评分器、MIDI、知识库参数）
├── main.py                # CLI 入口，参数解析
├── requirements.txt       # Python 依赖
│
├── src/
│   ├── graph.py           # LangGraph 工作流定义 + 结果导出
│   ├── state.py           # 状态类型定义 (MusicStudioState)
│   │
│   ├── nodes/             # 智能体节点
│   │   ├── melody_agent.py     # 加载/截取旋律片段
│   │   ├── arranger_agent.py   # 调用 LLM 生成伴奏候选（多策略）
│   │   ├── critic_agent.py     # 评分 + 排序 + 保留全局最佳
│   │   └── reflection_agent.py # 分析差异 + 结构化改写计划
│   │
│   └── tools/             # 工具模块
│       ├── llm_client.py       # LLM 封装（OpenAI 兼容，含候选分析与 JSON 计划解析）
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
| `--num-candidates` | `2` | 每轮候选数 |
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
2. **提取证据** - 使用 `problem_bars` 和 `prefix_delta_wrong` 辅助定位问题
3. **生成建议** - 给下一轮 Arranger 输出文字建议与结构化改写计划

**当前结构化计划**:

```json
{
  "preserve": ["下一轮必须保留的高分特征"],
  "adjust": ["下一轮优先修改的位置或模式"],
  "avoid": ["下一轮应避免重犯的问题"],
  "evidence": ["评分差异依据"]
}
```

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
    round_best_result: Dict        # 当前轮最佳候选
    global_best_result: Dict       # 全局历史最佳候选
    
    # 评分结果
    current_score: float           # 当前全局最佳分数
    
    # 反思与知识库
    skill_library: List[str]       # 编曲经验知识库
    skill: str                     # 本轮总结的经验
    improvement_suggestion: str    # 给下一轮的改进建议
    improvement_plan: Dict         # preserve / adjust / avoid / evidence
    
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
└── history.json            # 运行历史记录（含 workflow / 计划 / 最佳候选）
```

`history.json` 当前包含：

- `summary`
  - `final_score`
  - `global_best_iteration`
  - `global_best_candidate_index`
- `melody`
  - 本次旋律来源、tempo、tokens 预览
- `workflow`
  - 每轮 `arranger / critic / reflection` 的输入输出摘要
- `final_output`
  - 最终导出的 melody / accompaniment / combined MIDI 路径

## 已修复问题

1. **小节数计算错误**: `_infer_total_bars` 返回 9 而非 8（已修复）
2. **Tempo 不匹配**: 伴奏现在使用旋律的 tempo，合并时长一致
3. **后续低分覆盖首轮高分**: 已改为保留 `global_best_result`
4. **反思建议为空**: 已改为结构化输出 `improvement_plan`

## 待修复问题

1. **单次运行的局部经验误写入全局知识库**
2. **旋律末尾空小节在 REMI / MIDI 转换链路中丢失**
3. **`final_combined.mid` 未完整继承旋律的 tempo / 拍号信息**
4. **局部修复建议与可迁移规则尚未分层**

## 相关文档

- [README.md](./README.md) - 项目使用说明
- [student_match_scorer/README.md](./student_match_scorer/README.md) - 评分器详细文档
