"""Read a chat answer aloud with clear, natural server voices.

The browser voices are often robot-like and Nepali may be missing on a
PC. This module makes a small MP3 on the server with the free
edge-tts neural voices (the Microsoft Edge voices) and the browser
plays that file. If the voice service is unreachable, the caller
falls back to the browser voice.
"""

from __future__ import annotations

import asyncio
import re

try:
    import edge_tts
except ImportError:  # pragma: no cover - handled at runtime with a clear error
    edge_tts = None

VOICES = {
    "en": "en-US-AriaNeural",
    "ne": "ne-NP-HemkalaNeural",
    # Maithili: no neural voice exists yet. Use the clear Nepali neural
    # voice (same Devanagari script). If a voice key is set, the paid
    # Maithili service is used on the server only - key stays in .env,
    # never sent to the browser.
    "mai": "ne-NP-HemkalaNeural",
}

MAX_CHARS = 1500


def clean_text(text) -> str:
    """Strip chat markdown so the voice does not read symbols aloud."""
    clean = str(text or "")
    clean = re.sub(r"https?://\S+", "", clean)
    clean = re.sub(r"[*_`#>]+", " ", clean)
    clean = re.sub(r"(?m)^\s*[-•·]\s+", "", clean)
    clean = re.sub(r"[\U0001F000-\U0001FAFF☀-➿️]", "", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:MAX_CHARS]


def detect_language(text, language=None) -> str:
    """Known language code wins; otherwise guess from the script."""
    code = str(language or "").strip().lower()
    if code in VOICES:
        return code
    if re.search(r"[ऀ-ॿ]", text or ""):
        # Devanagari covers Nepali and Maithili. Nepali is the default.
        return "ne"
    return "en"


def voice_for(language=None, text="") -> str:
    return VOICES[detect_language(text, language)]


async def _synth(text: str, voice: str) -> bytes:
    # A slightly slower rate reads more clearly for a listener.
    communicate = edge_tts.Communicate(text, voice, rate="-5%")
    chunks = []
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


def synthesize(text, language=None) -> bytes:
    """Return MP3 bytes for the text in the chosen language."""
    clean = clean_text(text)
    if not clean:
        raise ValueError("Nothing to read aloud.")
    if edge_tts is None:
        raise RuntimeError("The voice library (edge-tts) is not installed.")
    voice = voice_for(language, clean)
    last_error = None
    for _attempt in range(2):
        try:
            audio = asyncio.run(_synth(clean, voice))
            if audio:
                return audio
            last_error = RuntimeError("The voice service returned no sound.")
        except Exception as error:  # the free voice service can hiccup once
            last_error = error
    raise RuntimeError(f"The voice service did not answer: {last_error}")
