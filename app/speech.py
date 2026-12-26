"""Speech in (Groq Whisper) and speech out (Edge TTS, free, no key)."""
import io
import re

import edge_tts
from groq import Groq

from . import config

URDU_CHARS = re.compile(r"[\u0600-\u06FF]")
# Biases Whisper toward the right script and the clinic's vocabulary.
STT_PROMPT = "کلینک میں اپوائنٹمنٹ بکنگ۔ نام، فون نمبر، تاریخ، وقت، صفائی، فلنگ، روٹ کینال۔"
_client: Groq | None = None


def transcribe(audio: bytes, filename: str = "audio.webm") -> str:
    global _client
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is required for speech-to-text.")
    _client = _client or Groq(api_key=config.GROQ_API_KEY)
    result = _client.audio.transcriptions.create(
        file=(filename, audio), model=config.STT_MODEL, language=config.STT_LANGUAGE or None,
        prompt=STT_PROMPT, temperature=0.0)
    return result.text.strip()


async def synthesize(text: str) -> bytes:
    """MP3 bytes for the reply, in an Urdu or English voice depending on the script."""
    voice = config.TTS_VOICE_UR if URDU_CHARS.search(text) else config.TTS_VOICE_EN
    buf = io.BytesIO()
    async for chunk in edge_tts.Communicate(text, voice).stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()
