# 多智能体协作符号音乐创作系统

## 项目概述

一个基于 LangGraph 的系统，用于为固定旋律生成伴奏。系统通过迭代生成多个候选伴奏，使用神经网络评分器评估匹配度，并通过反思机制分析高低分差异，为下一轮生成提供定向改写计划。

## 默认工作流

```text
现成旋律片段
    ↓
[Melody Agent] 加载指定 MIDI 的 8 小节片段
    ↓
[Arranger Agent] 每轮生成 N 个伴奏候选（可选多策略）
    ↓
[Critic Agent] 用 PairMatchScorer 评分并按 aggregated_score 排序
    ↓
[Reflection Agent] 分析候选差异，生成改写计划 + 沉淀经验（可选）
    ↓
保留当前最佳候选，如未达到最大轮数则继续下一轮
```

## 实验模式

系统支持多种运行模式，用于消融实验和对比研究：

```bash
# 完整模式（反思 + 运行内记忆 + 多策略）
python main.py --max-iterations 3 --num-candidates 3

# 无反思基线（仅评分排序，无迭代改进）
python main.py --no-reflection --memory-mode none --max-iterations 1

# 反思但无记忆
python main.py --memory-mode none --max-iterations 3

# Best-of-N 选择（无迭代，多候选选最佳）
python main.py --no-reflection --memory-mode none --max-iterations 1 --num-candidates 3
```

### 知识库模式

| `--memory-mode` | 行为 |
|-----------------|------|
| `none` | 不使用知识库 |
| `run`（默认） | 运行内记忆，经验在 state 中传递，不持久化 |
| `global` | 全局记忆，经验写入 `memory/skill_library.json` |


## DSL 文本格式

当前生成协议示例：

```text
BAR 1
P0: C3/8 E3/8 G3/8
P8: G2/8 D3/8

BAR 2
P0: A2/8 E3/8 A3/8
P8: E2/8 B2/8
```

字段含义：

- `BAR N`：小节编号（必须按顺序从 1 到 8）
- `PX`：小节内位置，P0-P15（16 分音符网格）
- `音名/时值`：如 `C3/8`，音名（C3）+ 时值（8 个 16 分音符）
- `EMPTY`：空小节标记

说明：

- 同一位置多个音符构成和弦（如 `P0: C3/8 E3/8 G3/8`）
- 音高范围：C2 (36) 到 C6 (84)（伴奏推荐）
- 时值范围：1 到 16（不能跨小节）
- 默认力度：80（MIDI 转换时使用）

## 评分说明

评分模块位于 [student_match_scorer](./student_match_scorer)，核心输出包括：

- `aggregated_score`：候选排序的主依据
- `prefix_delta_wrong`：每小节增量贡献，仅供诊断
- `problem_bars`：低贡献小节定位，仅供诊断

使用建议：

- 比较同一条旋律下多个伴奏候选时，优先看 `aggregated_score`
- 不要把 `problem_bars` 或 `prefix_delta_wrong` 当作绝对真值
- PairMatchScorer 本质是配对检索模型（区分原始配对 vs 非配对），不是音乐质量评估模型
- 验证指标：acc@1=61.8%, MRR=0.703（POP909 数据集）

## 运行方式

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置模型访问

当前 LLM 配置在 [config.py](./config.py) 中。

### 3. 运行

不指定旋律时，会从 [melody_example](./melody_example) 随机选择一个 MIDI 文件，并随机截取合法的 8 小节片段：

```bash
python3 main.py
```

指定伴奏风格提示：

```bash
python3 main.py \
  --prompt "写一个清晰、律动感强的流行钢琴伴奏"
```

指定旋律文件，并随机截取其中一个合法 8 小节片段：

```bash
python3 main.py \
  --melody-file melody_example/song244_melody_only.mid
```

指定旋律文件和起始小节：

```bash
python3 main.py \
  --melody-file melody_example/song244_melody_only.mid \
  --start-bar 0
```

调整每轮候选数和总轮数：

```bash
python3 main.py \
  --num-candidates 3 \
  --max-iterations 5
```

## CLI 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--prompt` | `为这段旋律写一个明快的流行风格伴奏` | 伴奏生成提示 |
| `--bars` | `8` | 片段长度，当前默认按 8 小节使用 |
| `--melody-file` | 空 | 指定现成旋律 MIDI；不传则从 `melody_example/` 随机选 |
| `--start-bar` | `-1` | 指定起始小节；不传则随机截取合法片段 |
| `--num-candidates` | `2` | 每轮伴奏候选数量 |
| `--max-iterations` | `5` | 最大候选轮数 |
| `--no-reflection` | `false` | 禁用反思节点（Critic 后直接判断是否继续） |
| `--memory-mode` | `run` | 知识库作用域：`none` / `run` / `global` |
| `--no-strategy` | `false` | 禁用多策略生成（所有候选使用相同 prompt） |

## 输出结构

每次运行都会创建一个独立输出目录：

```text
output/<timestamp>_<prompt>/
├── melody.mid                  # 固定旋律片段
├── candidate_r0_c0.mid         # 第 0 轮候选 0
├── candidate_r0_c1.mid         # 第 0 轮候选 1
├── candidate_r1_c0.mid         # 后续轮候选
├── ...
├── final_combined.mid          # 最终旋律+伴奏合并 MIDI
└── history.json                # 运行历史与候选评分记录
```

`history.json` 中会记录：

- 本次 prompt、旋律源文件、片段起始小节
- 每轮所有候选的分数和排序
- 每轮被保留的最佳候选
- Reflection 的 skill 和 suggestion
- 运行内知识库快照
- 最终输出 MIDI 路径

## 数据集

### POP909 子集

位于 `out/keep/` 目录，共 369 首歌，每首包含：

- `XXX_aligned.mid` — 对齐后的完整 MIDI（Track 0: MELODY, Track 1: PIANO）
- `XXX_aligned_flute.mid` — 双轨 MIDI（旋律 Flute + 伴奏 Piano）
- `aligned_chord_symbol.csv` — 和弦标注（offset_qb, root, quality, bass, local_key）

旋律提取方式：Track 0（`name="MELODY"`, program=73/Flute）。
伴奏提取方式：Track 1（`name="PIANO"`, program=0）。

### 开发测试旋律

`melody_example/` 目录包含单文件 `song244_melody_only.mid`，用于快速开发测试。

## 项目结构

```text
.
├── README.md
├── AGENTS.md                  # AI 助手项目上下文指南
├── TODO_ISSUES.md             # 待办事项追踪
├── config.py                  # 全局配置
├── main.py                    # CLI 入口
├── requirements.txt
├── melody_example/             # 开发测试旋律（单文件）
├── out/keep/                  # POP909 数据集子集（369 首）
├── output/                    # 运行输出
├── memory/                    # 全局知识库（仅 global 模式写入）
├── src/
│   ├── graph.py               # LangGraph 工作流定义
│   ├── state.py               # 状态定义
│   ├── nodes/
│   │   ├── melody_agent.py    # 加载固定旋律片段
│   │   ├── arranger_agent.py  # 生成多候选伴奏
│   │   ├── critic_agent.py    # 评分排序
│   │   └── reflection_agent.py# 分析差异 + 改写计划
│   └── tools/
│       ├── llm_client.py      # LLM 封装
│       ├── melody_loader.py   # 旋律加载与切片
│       ├── dsl_converter.py    # DSL ↔ MIDI ↔ Pianoroll 转换
│       ├── scorer_wrapper.py  # 评分器封装
│       ├── feedback_generator.py  # 反馈报告生成（备用）
│       └── memory_store.py    # 知识库持久化
└── student_match_scorer/       # 评分模型与独立 README
```

## student_match_scorer

评分器子模块有独立文档，见：

- [student_match_scorer/README.md](./student_match_scorer/README.md)

它负责：

- 读取旋律 MIDI 与伴奏 MIDI
- 输出 `aggregated_score`
- 提供窗口级和小节级诊断信息
