import os

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = os.getenv("LLM_MODEL", "anthropic/claude-3-haiku")

EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"

KNN_K = 5
KNN_FAST_EXIT_THRESHOLD = 0.95
KNN_FEW_SHOT_SIMILARITY_CUTOFF = 0.9
KNN_FEW_SHOT_TOP_N = 3

FEW_SHOT_MAX_TOTAL = 8

CONFIDENCE_AUTO = 0.75
CONFIDENCE_FLAG = 0.50

DATA_DIR = "data"
DATASET_PATH = f"{DATA_DIR}/external/test_dataset.csv"
EMBEDDINGS_PATH = f"{DATA_DIR}/processed/reviews_with_embeddings.parquet"
FEW_SHOTS_PATH = f"{DATA_DIR}/few_shots.json"
FEEDBACK_PATH = f"{DATA_DIR}/moderator_feedback.json"

BROKERS_LIST_PATH = f"{DATA_DIR}/external/brokers_list.txt"
BROKER_MASK_PLACEHOLDER = "[BROKER]"
MASK_BROKER_NAMES = False

CATEGORIES = [
    "Platform Usability",
    "Technical Performance and Reliability",
    "Trading Features and Tools",
    "Customer Support and Service",
    "Trading Terms and Promotions",
    "Asset and Product Offerings",
    "Trust, Security, and Regulation",
    "Account Management and Financial Transactions",
    "Mobile Trading",
    "Educational Resources and Beginner Support",
    "Community and Engagement",
    "Other",
]