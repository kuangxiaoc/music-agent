# AGENTS.md - 项目上下文指南

本文档为 AI 助手提供项目上下文，帮助理解代码结构和开发规范。

## 项目概述

**多智能体协作符号音乐创作系统** - 一个基于 LangGraph 的系统，用于为固定旋律生成伴奏。系统通过迭代生成多个候选伴奏，使用神经网络评分器评估匹配度，并通过反思机制分析高低分差异，为下一轮生成提供定向改写计划。

### 核心技术栈

- **LangGraph**: 工作流编排框架，定义智能体协作流程
- **LangChain + OpenAI 兼容 API**: LLM 调用层（默认使用通义千问 Qwen）
- **DSL 文本格式**: 基于小节的符号音乐表示，用于 LLM 输出和 MIDI 转换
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
│                              ┌─────────────┴─────────────┐    │
│                              │                           │    │
│                      ENABLE_REFLECTION=true          false  │
│                              │                           │    │
│                    ┌─────────▼─────────┐            (END)   │
│                    │ ReflectionAgent    │                   │
│                    │ (分析+沉淀)         │                   │
│                    └─────────┬─────────┘                   │
│                              │                              │
│                    ┌─────────▼─────────┐                   │
│                    │ 下一轮 Arranger   │                   │
│                    └───────────────────┘                   │
└─────────────────────────────────────────────────────────────────┘
```

### 工作流程

默认（ENABLE_REFLECTION=true）：
```
Melody → Arranger → Critic → Reflection → (循环到 Arranger 或 END)
```

无反思模式（`--no-reflection`）：
```
Melody → Arranger → Critic → (循环到 Arranger 或 END)
```

### 知识库三级隔离

知识库行为由 `config.MEMORY_MODE` 控制：

| 模式 | CLI 参数 | 行为 |
|------|----------|------|
| `none` | `--memory-mode none` | 不使用知识库，skill 不写入 state |
| `run` (默认) | `--memory-mode run` | 运行内记忆，skill 存在 state 中传递，不持久化到文件 |
| `global` | `--memory-mode global` | 全局记忆，skill 持久化到 `memory/skill_library.json` |

### 实验模式开关

| CLI 参数 | config 字段 | 说明 |
|----------|-------------|------|
| `--no-reflection` | `ENABLE_REFLECTION` | 禁用 Reflection 节点，Critic 后直接判断是否继续 |
| `--memory-mode {none,run,global}` | `MEMORY_MODE` | 知识库作用域 |
| `--no-strategy` | `ENABLE_STRATEGY` | 禁用多策略生成，所有候选使用相同 prompt |

### Reflection 输出分层

Reflection Agent 输出两类内容：

- **`skill`**（泛化经验）：可跨歌曲复用的编曲规律，不含具体 MIDI 音高值或小节号，长度控制在 50 字以内。根据 MEMORY_MODE 决定是否写入知识库。
- **`suggestion`**（局部建议）：包含具体音高、小节号的改写建议，仅供当前轮次使用，不持久化。

## 目录结构

```
.
├── config.py              # 全局配置（LLM、评分器、MIDI、知识库、实验模式参数）
├── main.py                # CLI 入口，参数解析
├── requirements.txt       # Python 依赖
│
├── src/
│   ├── graph.py           # LangGraph 工作流定义 + 结果导出
│   ├── state.py           # 状态类型定义 (MusicStudioState)
│   │
│   ├── nodes/             # 智能体节点
│   │   ├── melody_agent.py     # 加载/截取旋律片段
│   │   ├── arranger_agent.py   # 调用 LLM 生成伴奏候选（多策略可选）
│   │   ├── critic_agent.py     # 评分 + 排序 + 保留全局最佳
│   │   └── reflection_agent.py # 分析差异 + 结构化改写计划 + 知识沉淀
│   │
│   └── tools/             # 工具模块
│       ├── llm_client.py       # LLM 封装（OpenAI 兼容，含候选分析与 JSON 计划解析）
│       ├── dsl_converter.py    # DSL ↔ MIDI ↔ Pianoroll 转换（支持 target_bars 补齐空小节）
│       ├── scorer_wrapper.py   # 评分器封装
│       ├── feedback_generator.py  # 反馈报告生成（当前未在工作流中使用）
│       ├── melody_loader.py    # 旋律文件加载（含切片补齐）
│       └── memory_store.py     # 知识库持久化
│
├── student_match_scorer/  # 独立评分器子模块
│   ├── mel_acc_student/   # 评分模型代码
│   ├── checkpoints/       # 模型权重 (best_model.pth)
│   └── examples/          # 示例 MIDI 文件
│
├── out/keep/              # POP909 数据集子集（369 首，含 aligned_flute.mid 和 aligned.mid）
├── melody_example/        # 单文件旋律素材（用于开发测试）
├── output/                # 运行输出目录
└── memory/                # 全局知识库存储（仅 MEMORY_MODE=global 时写入）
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
# 默认运行（从 melody_example 随机选择旋律，含反思+运行内记忆）
python main.py

# 指定伴奏风格
python main.py --prompt "写一个爵士风格的钢琴伴奏"

# 指定旋律文件和起始小节
python main.py --melody-file melody_example/song244_melody_only.mid --start-bar 0

# 调整候选数和迭代轮数
python main.py --num-candidates 3 --max-iterations 5

# 禁用反思（基线对比实验）
python main.py --no-reflection --memory-mode none --max-iterations 1

# 仅单次生成，不做多候选选择
python main.py --no-reflection --memory-mode none --max-iterations 1 --num-candidates 1 --no-strategy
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
| `--no-reflection` | `false` | 禁用反思节点 |
| `--memory-mode` | `run` | 知识库作用域：`none` / `run` / `global` |
| `--no-strategy` | `false` | 禁用多策略生成 |

## 核心概念

### DSL 文本格式

LLM 输出的音乐表示格式：

```
BAR 1
P0: C3/8 E3/8 G3/8
P8: G2/8 D3/8

BAR 2
P0: A2/8 E3/8 A3/8
P8: E2/8 B2/8
```

| 标记 | 格式 | 说明 |
|------|------|------|
| `BAR N` | `BAR 1` ~ `BAR 8` | 小节编号（必须按顺序） |
| `PX` | `P0` ~ `P15` | 小节内位置（16 分音符网格） |
| `音名/时值` | `C3/8` | 音符：音名（C3）+ 时值（8 个 16 分音符） |
| `EMPTY` | `EMPTY` | 空小节标记 |

**注意**：
- 同一位置多个音符构成和弦（如 `P0: C3/8 E3/8 G3/8`）
- 音高范围：C2 (36) 到 C6 (84)（伴奏推荐）
- 时值范围：1 到 16（不能跨小节）
- 默认力度：80（MIDI 转换时使用）

### 评分机制

评分器 (`student_match_scorer`) 输出：

- `aggregated_score`: 总分，用于候选排序
- `prefix_delta_wrong`: 每小节增量分数（仅供参考）
- `problem_bars`: 问题小节索引（仅供参考）

**重要**: 分数主要用于候选间**相对比较**，不作为绝对评级标准。

### 评分器架构

`PairMatchGRU` 神经网络：BarEncoder (3-layer CNN) → pair matching MLP → GRU → attention pooling → scalar score。

- 训练数据集：POP909
- 验证指标：acc@1=61.8%, MRR=0.703
- 本质是旋律-伴奏**配对检索模型**（区分原始配对 vs 非配对），不是音乐质量评估模型

### POP909 数据集

位于 `out/keep/` 目录，共 369 首歌，每首包含：
- `XXX_aligned.mid` — 对齐后的完整 MIDI（Track 0: MELODY/Flute, Track 1: PIANO）
- `XXX_aligned_flute.mid` — 双轨 MIDI（旋律+伴奏）
- `aligned_chord_symbol.csv` — 和弦标注（offset_qb, root, quality, bass, local_key）

### 反思与知识库

**Reflection Agent** 职责：

1. **分析候选差异** - 对比旋律和高/低分候选伴奏
2. **提取证据** - 使用 `problem_bars` 和 `prefix_delta_wrong` 辅助定位问题
3. **生成建议** - 给下一轮 Arranger 输出文字建议与结构化改写计划
4. **沉淀经验** - 提取泛化的可迁移编曲规律（不含具体音高/小节号）

**当前结构化计划**:

```json
{
  "skill": "泛化经验（不含具体音高/小节号）",
  "preserve": ["下一轮必须保留的高分特征"],
  "adjust": ["下一轮优先修改的位置或模式"],
  "avoid": ["下一轮应避免重犯的问题"],
  "evidence": ["评分差异依据"],
  "suggestion": "具体改写建议（可包含具体音高/小节，供本轮使用）"
}
```

### 工作流状态 (MusicStudioState)

核心状态字段：

```python
class MusicStudioState(TypedDict):
    # 输入
    prompt: str                    # 伴奏提示

    # 生成内容
    melody_dsl: str               # 旋律 DSL 文本
    acc_dsl: str                  # 当前最佳伴奏 DSL 文本
    melody_midi_path: str          # 旋律 MIDI 路径
    acc_midi_path: str             # 伴奏 MIDI 路径
    melody_tempo: float            # 旋律的 tempo (BPM)
    candidate_results: List[Dict]  # 当前轮候选评分结果
    round_best_result: Dict        # 当前轮最佳候选
    global_best_result: Dict       # 全局历史最佳候选

    # 评分结果
    current_score: float           # 当前全局最佳分数

    # 反思与知识库
    skill_library: List[str]       # 运行内知识库
    skill: str                     # 本轮总结的泛化经验
    improvement_suggestion: str    # 给下一轮的局部建议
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
                    │               └── src/tools/dsl_converter.py
                    ├── arranger_agent.py
                    │       ├── src/tools/llm_client.py
                    │       └── src/tools/dsl_converter.py
                    ├── critic_agent.py
                    │       └── src/tools/scorer_wrapper.py
                    │               └── student_match_scorer/
                    └── reflection_agent.py
                            ├── src/tools/llm_client.py
                            └── src/tools/memory_store.py
```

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

# 实验模式配置
MEMORY_MODE = "run"           # "none" | "run" | "global"
ENABLE_REFLECTION = True      # 是否启用反思节点
ENABLE_STRATEGY = True        # 是否启用多策略生成
```

## 输出文件结构

每次运行创建独立输出目录：

```
output/<timestamp>_<prompt>/
├── melody.mid              # 旋律片段
├── candidate_r0_c0.mid     # 第 0 轮候选 0
├── candidate_r0_c1.mid     # 第 0 轮候选 1
├── ...
├── final_combined.mid      # 合并 MIDI（含 tempo/拍号/调号继承）
└── history.json            # 运行历史记录（含 workflow / 计划 / 最佳候选）
```

`history.json` 当前包含：

- `summary`
  - `final_score`
  - `global_best_iteration`
  - `global_best_candidate_index`
  - `skill_library`（运行内知识库快照）
- `melody`
  - 本次旋律来源、tempo、tokens 预览
- `workflow`
  - 每轮 `arranger / critic / reflection` 的输入输出摘要
- `final_output`
  - 最终导出的 melody / accompaniment / combined MIDI 路径

## 已修复问题

1. **`infer_total_bars` 不一致**：`scorer/midi_utils.py` 和 `melody_loader.py` 返回值差 1（已修复，统一为 `len(downbeats) - 1`）
2. **全局知识库污染**：每次运行都写入同一全局文件（已修复，默认 `MEMORY_MODE="run"`，仅运行内记忆）
3. **Reflection 输出混淆**：局部建议与可迁移规则未分层（已修复，skill 必须泛化、不含具体值）
4. **MIDI 切片不补齐**：末尾空小节被截断（已修复，`_slice_midi` 补齐标记音符）
5. **DSL 丢失空小节**：`midi_to_dsl` 不输出末尾无音符小节（已修复，新增 `target_bars` 参数）
6. **合并 MIDI 缺元信息**：`final_combined.mid` 丢失 tempo/拍号/调号（已修复，继承旋律 MIDI）
7. **合并 MIDI 长度不对齐**：旋律和伴奏时长不同导致错位（已修复，取较短者截断）
8. **无实验模式开关**：无法做干净消融实验（已修复，新增 `--no-reflection`、`--memory-mode`、`--no-strategy`）
9. **从 REMI 迁移到 DSL**：音乐表示方案从 REMI tokens 迁移到基于小节的 DSL 文本格式（已完成）

## 相关文档

- [README.md](./README.md) - 项目使用说明
- [TODO_ISSUES.md](./TODO_ISSUES.md) - 待办事项追踪
- [student_match_scorer/README.md](./student_match_scorer/README.md) - 评分器详细文档
