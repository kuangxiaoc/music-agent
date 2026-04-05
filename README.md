# 多智能体协作符号音乐创作系统

## 项目概述

当前默认版本聚焦一个更简单、更稳的首版工作流：

固定现成旋律的 8 小节片段 -> 每轮生成 3 个伴奏候选 -> 用 `student_match_scorer` 打分 -> 按 `aggregated_score` 排序 -> 仅基于最佳伴奏继续改进下一轮。

这版默认不再同时生成旋律和伴奏，也不再依赖复杂的反思路由来决定“改旋律还是改伴奏”。

## 默认工作流

```text
现成旋律片段
    ↓
[Melody Agent] 加载 melody_example 或指定 MIDI 的 8 小节片段
    ↓
[Arranger Agent] 每轮生成 3 个伴奏候选
    ↓
[Critic Agent] 分别评分并按 aggregated_score 排序
    ↓
保留当前最佳候选
    ↓
如未达到最大轮数，仅继续改伴奏
```

## 当前设计原则

- 默认只做“现成旋律 -> 生成伴奏”
- 每轮固定生成多个候选，再按分数比较，不做单样本硬迭代
- `problem_bars` 和 `prefix_delta_wrong` 只作为诊断参考，不作为自动决策依据
- `Velocity` 不再作为 LLM 输出协议的一部分
- REMI 默认协议现在只要求：`Bar_None`、`Position_X`、`Pitch_X`、`Duration_X`

## REMI 表示

当前生成协议示例：

```text
Bar_None Position_0 Pitch_60 Duration_8 Position_8 Pitch_64 Duration_8
```

字段含义：

- `Bar_None`：小节开始
- `Position_X`：小节内位置，默认 0-15
- `Pitch_X`：MIDI 音高
- `Duration_X`：时值

说明：

- LLM 提示词中不再要求输出 `Velocity_*`
- MIDI 转换层仍兼容旧格式；如果输入 token 中没有力度，会自动使用默认力度 `80`

## 评分说明

评分模块位于 [student_match_scorer](./student_match_scorer)，核心输出包括：

- `aggregated_score`：候选排序的主依据
- `prefix_delta_wrong`：每小节增量贡献，仅供诊断
- `problem_bars`：低贡献小节定位，仅供诊断

使用建议：

- 比较同一条旋律下多个伴奏候选时，优先看 `aggregated_score`
- 不要把 `problem_bars` 或 `prefix_delta_wrong` 当作绝对真值
- 目前默认流程不再用 `SCORE_THRESHOLD=0.8` 作为停止条件，停止条件是“达到最大候选轮数”

## 运行方式

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置模型访问

当前 LLM 配置在 [config.py](./config.py) 中。

### 3. 运行默认流程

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
| `--num-candidates` | `3` | 每轮伴奏候选数量 |
| `--max-iterations` | `5` | 最大候选轮数 |

## 输出结构

每次运行都会创建一个独立输出目录：

```text
output/<timestamp>_<prompt>/
├── melody.mid                  # 固定旋律片段
├── candidate_r0_c0.mid         # 第 0 轮候选 0
├── candidate_r0_c1.mid         # 第 0 轮候选 1
├── candidate_r0_c2.mid         # 第 0 轮候选 2
├── candidate_r1_c0.mid         # 后续轮候选
├── final_combined.mid          # 最终旋律+伴奏合并 MIDI
└── history.json                # 运行历史与候选评分记录
```

`history.json` 中会记录：

- 本次 prompt
- 实际使用的旋律源文件
- 旋律片段起始小节
- 每轮所有候选的分数
- 每轮被保留的最佳候选
- 最终输出 MIDI 路径

## 项目结构

```text
.
├── README.md
├── config.py
├── main.py
├── requirements.txt
├── melody_example/             # 现成旋律素材
├── output/                     # 运行输出
├── src/
│   ├── graph.py                # 默认 LangGraph 工作流
│   ├── state.py                # 状态定义
│   ├── nodes/
│   │   ├── melody_agent.py     # 加载固定旋律片段
│   │   ├── arranger_agent.py   # 生成多候选伴奏
│   │   ├── critic_agent.py     # 评分排序
│   │   └── reflection_agent.py # 旧实验代码，非默认路径
│   └── tools/
│       ├── llm_client.py
│       ├── melody_loader.py
│       ├── midi_converter.py
│       ├── scorer_wrapper.py
│       └── feedback_generator.py
└── student_match_scorer/       # 评分模型与独立 README
```

## student_match_scorer

评分器子模块有独立文档，见：

- [student_match_scorer/README.md](./student_match_scorer/README.md)

它负责：

- 读取旋律 MIDI 与伴奏 MIDI
- 输出 `aggregated_score`
- 提供窗口级和小节级诊断信息

## 当前限制

- 默认流程目前只支持“固定旋律 -> 生成伴奏”
- 片段长度虽然保留了 `--bars` 参数，但当前设计和评分配置主要围绕 8 小节
- 根流程不再使用记忆库作为核心机制
- `reflection_agent.py` 仍在仓库中，但不是默认工作流的一部分
