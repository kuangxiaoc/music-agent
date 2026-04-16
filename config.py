"""
项目配置文件
"""

# ============ LLM 配置 ============
# API 提供商选择: "qwen", "dmxapi", "bigmodel"
LLM_PROVIDER = "qwen"

# 通义千问配置（备用）
QWEN_MODEL = "qwen3.5-122b-a10b"
QWEN_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_API_KEY = "sk-bd27fbdad54e424e9e2b0a931b135c9f"

# DMXAPI 配置（免费，每分钟5次限制）
DMXAPI_MODEL = "glm-5.1-free"
DMXAPI_BASE = "https://www.dmxapi.cn/v1"
DMXAPI_KEY = "sk-tKPbFduXLvnmYPt3r5nNgyLZsecTYUt6bKWWOE1lQ386uW22"
DMXAPI_RATE_LIMIT = 5  # 每分钟最大请求数

# BigModel 配置（智谱 AI 官方）
BIGMODEL_MODEL = "glm-4.7"
BIGMODEL_API_BASE = "https://open.bigmodel.cn/api/paas/v4/"
BIGMODEL_API_KEY = "f7b8fff820a74fd1810d1bd96264a76b.F4EyarL3SDw2YvZv"  # 请填入你的 API Key
BIGMODEL_RATE_LIMIT = 100  # 每分钟最大请求数（根据你的套餐调整）

# 根据提供商选择配置
if LLM_PROVIDER == "qwen":
    LLM_MODEL = QWEN_MODEL
    LLM_API_BASE = QWEN_API_BASE
    LLM_API_KEY = QWEN_API_KEY
elif LLM_PROVIDER == "dmxapi":
    LLM_MODEL = DMXAPI_MODEL
    LLM_API_BASE = DMXAPI_BASE
    LLM_API_KEY = DMXAPI_KEY
else:  # bigmodel
    LLM_MODEL = BIGMODEL_MODEL
    LLM_API_BASE = BIGMODEL_API_BASE
    LLM_API_KEY = BIGMODEL_API_KEY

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

# ============ 协作模式配置 ============
# 协作模式: "solo"=单Agent, "two-agent"=Melody+Arranger, "three-agent"=+Critic, "full"=+Reflection
COLLABORATION_MODE = "full"
