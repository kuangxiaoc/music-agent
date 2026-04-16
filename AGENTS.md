# AGENTS.md - 项目上下文指南

本文档为 AI 助手提供项目上下文，帮助理解代码结构和开发规范。

## 项目概述

**多智能体协作符号音乐创作系统** - 一个基于 LangGraph 的系统，用于为固定旋律生成伴奏。系统通过迭代生成多个候选伴奏，使用神经网络评分器评估匹配度，并通过反思机制分析高低分差异，学习评分器偏好，为下一轮生成提供改进方向。

### 核心技术栈

- **LangGraph**: 工作流编排框架，定义智能体协作流程
- **LangChain + OpenAI 兼容 API**: LLM 调用层（支持 Qwen、BigModel、DMXAPI 等多提供商）
- **DSL 文本格式**: 基于小节的符号音乐表示，用于 LLM 输出和 MIDI 转换
- **PyTorch**: 评分模型推理
- **pretty_midi**: MIDI 文件处理

### 系统架构（偏好学习版）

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
│                    │ (偏好学习+差异洞察) │                   │
│                    └─────────┬─────────┘                   │
│                              │                              │
│                    ┌─────────▼─────────┐                   │
│                    │ 下一轮 Arranger   │                   │
│                    │ (带 scorer_preferences)               │
│                    └───────────────────┘                   │
└─────────────────────────────────────────────────────────────────┘
```

### 协作模式

系统支持 3 种协作模式，通过 `--mode` 参数切换：

| 模式 | 架构 | 说明 | 适用场景 |
|------|------|------|----------|
| `single` | Melody → Arranger → Critic → END | 单次生成 + 评分，不迭代 | Baseline 对比 |
| `feedback` | Melody → Arranger → Critic → (循环) | 评分反馈迭代 | 验证评分改进 |
| `full` | Melody → Arranger → Critic → Reflection → (循环) | 完整反思学习 | 默认研究模式 |

### 工作流程

默认（ENABLE_REFLECTION=true）：
```
Melody → Arranger → Critic → Reflection → (循环到 Arranger 或 END)
```

Reflection 输出：
- `scorer_preferences`: 从高低分候选差异中学习到的评分器偏好
- `contrast_insight`: 高低分候选的关键差异分析

### 实验模式开关

| CLI 参数 | config 字段 | 说明 |
|----------|-------------|------|
| `--no-reflection` | `ENABLE_REFLECTION` | 禁用 Reflection 节点，Critic 后直接判断是否继续 |
| `--memory-mode {none,run,global}` | `MEMORY_MODE` | 知识库作用域（当前未使用） |
| `--no-strategy` | `ENABLE_STRATEGY` | 禁用多策略生成，所有候选使用相同 prompt |

## 目录结构

```
.
├── config.py              # 全局配置（LLM 多提供商、评分器、MIDI、实验模式参数）
├── main.py                # CLI 入口，参数解析
├── run_experiment.py      # 批量实验脚本（自动选曲、遍历模式、统计）
├── analyze_results.py     # 结果分析脚本（分数对比图、报告）
├── requirements.txt       # Python 依赖
│
├── src/
│   ├── graph.py           # LangGraph 工作流定义 + 结果导出（支持 single/feedback/full 模式）
│   ├── state.py           # 状态类型定义 (MusicStudioState，13 个字段)
│   │
│   ├── nodes/             # 智能体节点
│   │   ├── melody_agent.py     # 加载/截取旋律片段
│   │   ├── arranger_agent.py   # 调用 LLM 生成伴奏候选（带偏好指导）
│   │   ├── critic_agent.py     # 评分（NN+规则检查）+ 排序 + 保留全局最佳
│   │   └── reflection_agent.py # 分析差异 + 偏好学习（带稳定性机制）
│   │
│   └── tools/             # 工具模块
│       ├── llm_client.py       # LLM 封装（多提供商 + 速率限制）
│       ├── dsl_converter.py    # DSL ↔ MIDI 转换（含自动修复）
│       ├── scorer_wrapper.py   # 评分器封装
│       ├── rule_checker.py     # 规则检查（和弦/节奏/音区/密度）
│       ├── preference_tracker.py # 偏好稳定性跟踪（冲突检测/融合/置信度）
│       ├── memory_store.py     # 知识库持久化（当前未使用）
│       └── reflection_strategy.py # 反馈衰减策略（当前未使用）
│
├── student_match_scorer/  # 独立评分器子模块
│   ├── mel_acc_student/   # 评分模型代码
│   ├── checkpoints/       # 模型权重 (best_model.pth)
│   └── examples/          # 示例 MIDI 文件
│
├── out/keep/              # POP909 数据集子集（369 首）
├── melody_example/        # 单文件旋律素材
├── output/                # 运行输出目录
└── memory/                # 全局知识库存储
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

### 配置 API

编辑 `config.py` 选择提供商：

```python
# API 提供商选择: "qwen", "dmxapi", "bigmodel"
LLM_PROVIDER = "bigmodel"
```

### 运行命令

```bash
# 默认运行
python main.py

# 指定旋律文件和起始小节
python main.py --melody-file out/keep/135/135_aligned_flute.mid --start-bar 10

# 调整候选数和迭代轮数
python main.py --num-candidates 3 --max-iterations 5

# 禁用反思（基线对比实验）
python main.py --no-reflection --memory-mode none --max-iterations 1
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
| `--mode` | `full` | 协作模式: `single` / `feedback` / `full` |
| `--no-reflection` | `false` | 禁用反思节点 |
| `--memory-mode` | `run` | 知识库作用域 |
| `--no-strategy` | `false` | 禁用多策略生成 |

### 批量实验脚本

```bash
# 运行批量实验（5 首歌曲，3 种模式对比）
python run_experiment.py --num-songs 5 --modes all

# 指定模式对比
python run_experiment.py --num-songs 5 --modes full feedback single

# 分析实验结果
python analyze_results.py experiment_results/exp_YYYYMMDD_HHMMSS
```

**实验脚本功能**：
- 自动从 POP909 子集随机选择 N 首旋律
- 遍历指定协作模式（single / feedback / full）
- 自动运行实验并记录结果
- 生成统计摘要（成功率、平均分、最高/最低分）

**分析脚本功能**：
- 生成分数对比图（箱线图）
- 生成成功率对比图（柱状图）
- 生成文本报告（含模式对比表格、错误分析）

## 核心概念

### 协作模式对比

| 模式 | 工作流 | 迭代 | 核心差异 | 适用场景 |
|------|--------|------|----------|----------|
| `single` | Melody → Arranger → Critic → END | ❌ | 单次生成 + 评分，无迭代 | Baseline 对比 |
| `feedback` | Melody → Arranger → Critic → 循环 | ✅ | 评分反馈迭代，LLM 根据分数调整 | 验证评分改进 |
| `full` | Melody → Arranger → Critic → Reflection → 循环 | ✅ | + 反思学习，总结经验、沉淀规律 | 默认研究模式 |

**关键区别**：
- `single` vs `feedback`: 验证"评分反馈迭代"是否比"单次生成"更好
- `feedback` vs `full`: 验证"反思学习"是否能让 LLM 提炼出音乐规律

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
- 同一位置多个音符构成和弦
- 音高范围：C2 (36) 到 C6 (84)（伴奏推荐）
- 时值范围：1 到 16（不能跨小节）
- DSL 解析器支持自动修复跨小节音符、重复音高等格式问题

### 评分机制

系统使用**双评分机制**（神经网络 + 规则检查），采用**分数用途分离**设计：

#### 分数类型与用途

| 分数类型 | 范围 | 用途 | 存储 |
|----------|------|------|------|
| `nn_score` | ~[-10, +2] | 跨轮比较、global_best 选择、stagnant_rounds 计算、最终导出 | `nn_score` |
| `nn_normalized` | 0-100 | 同轮候选排序 | `nn_normalized` |
| `rule_score` | 0-100 | 规则检查原始分 | `rule_score` |
| `combined_score` | 0-100 | 同轮排序用 | `score` |

#### 1. 神经网络评分器（80% 权重）

评分器 (`student_match_scorer`) 输出原始分数约 `[-10, +2]`：
- `aggregated_score`: NN 原始分数，**用于跨轮比较**

**重要**: 分数主要用于候选间**相对比较**，不作为绝对评级标准。

#### 2. 规则检查（20% 权重）

基于音乐理论规则的静态分析，补充神经网络评分器：

| 检查项 | 权重 | 原理 | 满分条件 |
|--------|------|------|----------|
| **音区分布** | 40% | 检查音符在 C2-C6 范围内 | 无超出范围音符 |
| **和弦一致性** | 30% | 检测不和谐音程（小二度） | 所有多音位置构成合理和弦 |
| **节奏合理性** | 15% | 检查连续空小节 | 无连续 >2 空小节 |
| **密度平衡** | 15% | 检查各小节间密度方差 | 无突兀跳跃（>10 音符差异） |

**综合分数计算**：
```
# 同轮归一化
nn_normalized = min-max(nn_score) → 0-100
rule_normalized = min-max(rule_score) → 0-100

# 融合分数（仅用于同轮排序）
combined_score = nn_normalized × 0.8 + rule_normalized × 0.2
```

**关键设计**：
- 同轮排序使用 `combined_score`（归一化后可比）
- 跨轮比较使用原始 `nn_score`（绝对质量）
- 规则检查已重构为**硬约束**（无风格偏置），只检测明确的音乐理论问题

规则检查的作用：防止神经网络评分器因 bias 给出音乐理论上明显错误的伴奏高分。

#### 分数流程图

```
原始 NN 分数 (~[-10, +2])
        │
        ├────────────────────────────────────────────┐
        │                                            │
        ▼                                            ▼
  同轮 min-max 归一化 (0-100)              保存原始 nn_score
        │                                            │
        ▼                                            │
  与规则分数融合                            用于跨轮比较
  (0.8 * NN + 0.2 * Rule)                         │
        │                                            │
        ▼                                            │
  combined_score (同轮排序用)              global_best 选择
        │                                            │
        │                                            │
        └────────────────────────────────────────────┘
                             │
                             ▼
                    最终导出使用 nn_score
```

### 评分器架构

`PairMatchGRU` 神经网络：BarEncoder (3-layer CNN) → pair matching MLP → GRU → attention pooling → scalar score。

- 训练数据集：POP909
- 验证指标：acc@1=61.8%, MRR=0.703
- 本质是旋律-伴奏**配对检索模型**，不是音乐质量评估模型

### 偏好稳定性机制

Reflection Agent 使用 `PreferenceTracker` 维护历史偏好，避免被单轮噪声覆盖：

**功能**：
1. **冲突检测**：比较新旧偏好的关键词重叠度（Jaccard 相似度 < 0.3 视为冲突）
2. **偏好融合**：冲突时融合新旧偏好，而非简单覆盖
3. **置信度评估**：根据分数差距评估偏好可信度（差距越大，置信度越高）

**语义映射**：将相似概念映射到共同词汇，减少误判冲突：
```
"低频" / "低音" / "超低音" → "低频"
"稀疏" / "留白" / "空隙" / "呼吸" → "稀疏"
"和声" / "和弦" → "和声"
```

**示例**：
```
第 1 轮偏好: "和声功能性、节奏织体一致、休止小节低频支撑" (置信度 11%)
第 2 轮偏好: "超低音区根基 + 中高音区和声稀疏 + 历史偏好融合" (置信度 93%)
```

### 早停机制

当连续 2 轮无显著改进时，自动停止迭代，避免过拟合评分器。

**触发条件**：`stagnant_rounds >= 2`

### 工作流状态 (MusicStudioState)

```python
class MusicStudioState(TypedDict):
    # ========== 核心内容 ==========
    prompt: str                    # 伴奏提示
    melody_dsl: str               # 旋律 DSL 文本
    acc_dsl: str                  # 当前最佳伴奏 DSL 文本
    melody_midi_path: str          # 旋律 MIDI 路径
    acc_midi_path: str             # 伴奏 MIDI 路径
    melody_tempo: float            # 旋律的 tempo (BPM)

    # ========== 来源信息 ==========
    melody_source_file: str        # 旋律来源文件
    source_start_bar: int          # 起始小节

    # ========== 当前轮次（临时）==========
    candidate_results: List[Dict]  # 当前轮候选评分结果

    # ========== 最佳结果（持久）==========
    global_best_result: Dict       # 全局历史最佳候选

    # ========== 偏好学习 ==========
    scorer_preferences: str        # 学习到的评分器偏好
    contrast_insight: str          # 高低分差异洞察

    # ========== 流程控制 ==========
    iteration_count: int           # 当前迭代次数
    stagnant_rounds: int           # 连续无改进轮数

    # ========== 历史记录 ==========
    history: List[Dict]            # 迭代历史记录

    # ========== 配置与输出 ==========
    bars: int                      # 小节数
    output_dir: str                # 输出目录
```

## 配置说明

### LLM 多提供商配置

```python
# config.py

# API 提供商选择: "qwen", "dmxapi", "bigmodel"
LLM_PROVIDER = "bigmodel"

# 通义千问配置
QWEN_MODEL = "qwen3-max-2026-01-23"
QWEN_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# DMXAPI 配置（免费，每分钟5次限制）
DMXAPI_MODEL = "glm-5.1-free"
DMXAPI_BASE = "https://www.dmxapi.cn/v1"
DMXAPI_RATE_LIMIT = 5

# BigModel 配置（智谱 AI 官方）
BIGMODEL_MODEL = "glm-4.7"
BIGMODEL_API_BASE = "https://open.bigmodel.cn/api/paas/v4/"
BIGMODEL_RATE_LIMIT = 100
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
└── history.json            # 运行历史记录
```

`history.json` 包含：
- `summary`: 
  - `final_score`: 原始 NN 分数（可跨轮比较）
  - `final_normalized_score`: 归一化分数（仅供参考）
  - 最佳轮次、最佳候选索引
- `melody`: 旋律来源、tempo、DSL 预览
- `workflow`: 每轮 arranger/critic/reflection 的输入输出
- `final_output`: 最终导出的文件路径

## 实验结果总结（2026-04）

### 验证实验统计

| 日期 | 歌曲 | 最终分数 | 最佳轮次 | 状态 |
|------|------|----------|----------|------|
| 4/10 | song244 | -1.72 | R2 | 中等 |
| 4/10 | song244 | **+0.997** | R4 | ✅ 成功 |
| 4/10 | song244 | **+0.087** | R3 | ✅ 成功 |
| 4/11 | song244 | -6.30 | R4 | 失败 |
| 4/11 | song244 | -3.27 | R0 | 失败 |
| 4/14 | song300 | -8.89 | R1 | 失败 |

### 关键发现

1. **成功率不稳定**
   - 前 3 组实验：67% 达到正分
   - 后 3 组实验：0% 达到正分

2. **偏好学习矛盾问题**
   - 成功实验：偏好方向一致（始终强调"低音区"、"三和弦"）
   - 失败实验：偏好方向摇摆（如：中音区→低音区→极低音区）

3. **根本原因**
   - 评分器噪声敏感：当分数差距小时，Reflection 从噪声中提取错误偏好
   - 缺乏偏好记忆：每轮独立学习，可能覆盖之前的有效偏好
   - LLM 生成随机性：即使学习了正确偏好，生成结果仍可能偏离

### 待改进方向

1. **偏好稳定性检测** - ✅ 已实现 PreferenceTracker
2. **早停机制** - ✅ 已实现，连续 2 轮无改进时停止迭代
3. **扩大候选数量** - 增加找到高质量样本的概率
4. **偏好置信度评估** - ✅ 已实现，根据原始 NN 分数差距调整偏好可信度
5. **规则检查硬约束化** - ✅ 已重构，移除风格偏置

## 已修复问题

1. **`infer_total_bars` 不一致**：统一为 `len(downbeats) - 1`
2. **全局知识库污染**：默认 `MEMORY_MODE="run"`
3. **DSL 跨小节音符**：`parse_with_repair` 自动修复
4. **State 冗余**：从 19 字段简化到 13 字段
5. **单提供商限制**：支持 Qwen/BigModel/DMXAPI 多提供商
6. **API 速率限制**：添加 `RateLimiter` 类
7. **协作模式切换**：新增 `--mode` 参数，支持 single/feedback/full 三种模式（合并原 solo/two-agent，因 MelodyAgent 仅加载 MIDI 无创意工作）
8. **偏好稳定性**：Reflection 新增 PreferenceTracker，避免被单轮噪声覆盖
9. **早停机制**：连续 2 轮无显著改进时自动停止迭代
10. **双评分机制**：神经网络评分器 + 规则检查（和弦/节奏/音区/密度），降低单一评分器偏差

### 2026-04-16 修复 (P0/P1)

11. **分数校准问题**：NN 分数 (~[-10, +2]) 与 Rule 分数 (0-100) 量级差距 40 倍，现已采用同轮 min-max 归一化解决
12. **评分对象不一致**：NN 评分修复后 MIDI，规则检查原始 DSL，现已统一为 `repaired_tokens`
13. **规则检查风格偏置**：原规则包含风格偏好（如"理想密度 4-8"），已重构为纯硬约束
14. **跨轮比较失效**：原使用同轮归一化分数比较跨轮候选，现已改用原始 `nn_score`
15. **反思置信度虚高**：原使用归一化分数差距，现已改用原始 `nn_score_gap`
16. **最终导出分数错误**：原 history.json 和实验结果使用归一化分数，现已改用原始 `nn_score` 作为 `final_score`
17. **控制台输出 NameError**：原引用已删除的 `final_score` 变量，已修复为 `final_nn_score` 和 `final_normalized_score`

## 相关文档

- [README.md](./README.md) - 项目使用说明
- [TODO_ISSUES.md](./TODO_ISSUES.md) - 待办事项追踪
- [student_match_scorer/README.md](./student_match_scorer/README.md) - 评分器详细文档
