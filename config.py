"""
项目配置文件
"""

# ============ LLM 配置 ============
LLM_MODEL = "qwen3.5-flash"  # 可改为其他兼容 OpenAI 格式的模型
LLM_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"  # 通义千问 API
LLM_API_KEY = "sk-bd27fbdad54e424e9e2b0a931b135c9f"  
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 4096

# ============ 评分器配置 ============
SCORE_THRESHOLD = 0.8  # 兼容旧流程保留，默认工作流不再依赖
MAX_ITERATIONS = 5  # 最大迭代次数
WINDOW_BARS = 8  # 评分窗口大小（小节数）
PROBLEM_BAR_THRESHOLD = 0  # 识别问题小节的增量阈值

# ============ MIDI 配置 ============
DEFAULT_TEMPO = 120  # 默认 BPM
DEFAULT_TIME_SIGNATURE = (4, 4)  # 默认拍号
STEPS_PER_BAR = 16  # 每小节步数

# ============ 记忆存储配置 ============
MEMORY_DIR = "memory"
SKILL_LIBRARY_FILE = "skill_library.json"

# ============ 数据源配置 ============
MELODY_EXAMPLE_DIR = "melody_example"
DEFAULT_NUM_CANDIDATES = 3

# ============ 输出配置 ============
OUTPUT_DIR = "output"
