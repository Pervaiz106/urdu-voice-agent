"""All settings in one place. Override any of them with environment variables or a .env file."""
import os

from dotenv import load_dotenv

load_dotenv()

# --- LLM provider (switch without code changes) ---
# groq (free tier, default) | openai | anthropic | google
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "llama-3.3-70b-versatile")  # same provider; "" disables
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# --- Speech ---
STT_MODEL = os.getenv("STT_MODEL", "whisper-large-v3")   # Groq Whisper
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "ur")           # "" = auto-detect
TTS_VOICE_UR = os.getenv("TTS_VOICE_UR", "ur-PK-UzmaNeural")
TTS_VOICE_EN = os.getenv("TTS_VOICE_EN", "en-IN-NeerjaNeural")

# --- Cost tracking (USD per 1M tokens). Set these to your provider's current prices. ---
PRICE_INPUT_PER_M = float(os.getenv("PRICE_INPUT_PER_M", "0.15"))
PRICE_OUTPUT_PER_M = float(os.getenv("PRICE_OUTPUT_PER_M", "0.60"))

# --- Optional tracing with Langfuse (free cloud tier or self-hosted) ---
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")

# --- Storage ---
DB_PATH = os.getenv("DB_PATH", "bookings.db")             # bookings, handoffs, metrics
CHECKPOINT_DB = os.getenv("CHECKPOINT_DB", "memory.db")   # conversation memory (LangGraph)

# --- Guardrails ---
MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "500"))
MAX_REPLY_CHARS = int(os.getenv("MAX_REPLY_CHARS", "400"))
RECURSION_LIMIT = int(os.getenv("RECURSION_LIMIT", "20"))

# --- Business rules for the demo clinic ---
CLINIC_NAME = os.getenv("CLINIC_NAME", "Shifa Dental Clinic, Lahore")
TIMEZONE = "Asia/Karachi"
OPEN_HOUR = 10          # first slot 10:00
CLOSE_HOUR = 18         # last slot starts 17:30
SLOT_MINUTES = 30
CLOSED_WEEKDAYS = {6}   # Monday=0 ... Sunday=6
MAX_DAYS_AHEAD = 30

SERVICES = {
    "checkup": {"urdu": "معائنہ", "price_pkr": 1500},
    "scaling": {"urdu": "دانتوں کی صفائی", "price_pkr": 4000},
    "filling": {"urdu": "فلنگ", "price_pkr": 5000},
    "root_canal": {"urdu": "روٹ کینال", "price_pkr": 18000},
    "extraction": {"urdu": "دانت نکلوانا", "price_pkr": 3500},
}

CLINIC_INFO = {
    "address": "45-B, Main Boulevard, Gulberg III, Lahore. Opposite the Liberty roundabout.",
    "hours": "Monday to Saturday, 10 AM to 6 PM. Closed on Sundays.",
    "parking": "Free parking is available in front of the clinic.",
    "payment": "Cash, debit/credit cards, JazzCash and Easypaisa are accepted.",
    "insurance": "Most corporate panels are accepted; bring your panel card.",
    "aftercare_extraction": "Do not rinse or spit for 24 hours, avoid hot food, and take prescribed painkillers.",
    "aftercare_scaling": "Mild sensitivity for 1-2 days is normal; avoid very cold drinks.",
    "emergency": "For severe pain, swelling or bleeding, the caller is transferred to staff immediately.",
}
