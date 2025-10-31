"""
Configuration loader for the Video RAG application
"""
import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

load_dotenv()

# ================================
# API Configuration
# ================================
OPENROUTER_API_KEY = os.getenv(
    "OPENROUTER_API_KEY"
)
OPENROUTER_BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL"
)

# ================================
# Model Configuration
# ================================
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "meta-llama/llama-3.2-3b-instruct:free")

# ================================
# Vector Database Configuration
# ================================
VECTOR_SIZE = int(os.getenv("VECTOR_SIZE", "384"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "video_segments")
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))

# ================================
# Audio Processing Configuration
# ================================
AUDIO_SAMPLE_RATE = int(os.getenv("AUDIO_SAMPLE_RATE", "16000"))
AUDIO_CHANNELS = int(os.getenv("AUDIO_CHANNELS", "1"))

# ================================
# UI Configuration
# ================================
PAGE_TITLE = os.getenv("PAGE_TITLE", "Video RAG Assistant")
PAGE_ICON = os.getenv("PAGE_ICON", "🎥")
MAX_SEGMENTS_DISPLAY = int(os.getenv("MAX_SEGMENTS_DISPLAY", "10"))

# ================================
# LLM Configuration
# ================================
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "500"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))

# ================================
# File Configuration
# ================================
SUPPORTED_VIDEO_FORMATS = os.getenv("SUPPORTED_VIDEO_FORMATS", "mp4,avi,mov").split(",")
KEYFRAME_FORMAT = os.getenv("KEYFRAME_FORMAT", "jpg")
