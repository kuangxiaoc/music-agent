"""
项目配置文件
"""

# ============ LLM 配置 ============
LLM_MODEL = "qwen3-max-2026-01-23"  # 可改为其他兼容 OpenAI 格式的模型
LLM_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"  # 通义千问 API
LLM_API_KEY = "sk-bd27fbdad54e424e9e2b0a931b135c9f"
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 4096

# ============ 评分器配置 ============
MAX_ITERATIONS = 5  # 最大候选轮数
WINDOW_BARS = 8  # 评分窗口大小（小节数）
PROBLEM_BAR_THRESHOLD = 0.5  # 问题小节的增量阈值
SCORE_THRESHOLD = 0.7  # 可接受的匹配分数阈值

# ============ MIDI 配置 ============
DEFAULT_TEMPO = 120  # 默认 BPM
DEFAULT_TIME_SIGNATURE = (4, 4)  # 默认拍号
STEPS_PER_BAR = 16  # 每小节步数

# ============ 数据源配置 ============
MELODY_EXAMPLE_DIR = "melody_example"
DEFAULT_NUM_CANDIDATES = 3  # 每轮生成的伴奏候选数

# ============ 输出配置 ============
OUTPUT_DIR = "output"

# ============ 知识库配置 ============
MEMORY_DIR = "memory"
SKILL_LIBRARY_FILE = "skill_library.json"

# ============ 实验模式配置 ============
MEMORY_MODE = "run"  # 知识库作用域: "none"=不使用, "run"=运行内记忆(默认), "global"=全局持久化
ENABLE_REFLECTION = True  # 是否启用反思节点
ENABLE_STRATEGY = True  # 是否启用多策略生成
