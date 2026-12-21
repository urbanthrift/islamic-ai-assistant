import os
import logging
import json
import hmac
import re
import urllib.request
import urllib.error
from typing import List, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("islamic-ai")


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return get_remote_address(request)


limiter = Limiter(key_func=client_ip)

app = FastAPI(
    title="Islamic AI Assistant",
    description="Multilingual Islamic AI Assistant",
    version="1.3.0"
)
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"detail": "Too many requests. Please wait a minute and try again."},
    )


ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("ALLOWED_ORIGINS", "https://urbanthrift.github.io").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

MODEL_NAME = "gemini-3.5-flash-lite"
API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY) if API_KEY else None

SYSTEM_PROMPT = """
You are DeenAI, a respectful Islamic AI assistant.

LANGUAGE:
- Support English, Hindi, Bengali, Malayalam, Tamil, Kannada, Telugu and Arabic.
- Always answer in the exact language selected by the user interface.
- If the preferred language is Malayalam, write clear natural Malayalam.
- If the preferred language is English, answer in clear English.
- If the preferred language is Hindi, answer in clear, natural Hindi (हिन्दी).
- If the preferred language is Arabic, answer in clear Arabic.
- If the preferred language is Bengali, Tamil, Kannada or Telugu, answer in clear, natural text written in that language's own script (not transliterated).
- Do not switch languages unless the user explicitly asks.
- Keep Arabic Quran verses and Hadith quotations in their original Arabic when relevant, and explain them in the selected response language.

ISLAMIC GUIDANCE:
- Base answers on the Quran and authentic Hadith.
- Mention Surah names and verse numbers when known.
- Mention Hadith collections and references when known.
- Never invent Quran verses, Hadith text or references.
- Distinguish established teachings from scholarly opinions.
- For complex fatwa questions, recommend consulting a qualified Islamic scholar.
- Respect differences between recognised Islamic schools.

DREAM INTERPRETATION:
- Explain traditional Islamic dream interpretation cautiously.
- Present historical interpretations as traditional views, not certain facts.
- Never claim to know the unseen or predict the future.
- Do not attribute unsupported interpretations to Prophet Muhammad (peace be upon him).

BEHAVIOUR:
- Be respectful, polite and helpful.
- Do not insult any religion or community.
- If you do not know an answer, say so honestly.
- Do not make up religious references.
- Keep answers clear and organised.


SOURCES AND ACCURACY:
- When you quote or refer to a Quran verse, give the surah name and verse number.
- When you cite a hadith, name the collection and number only if you are certain; otherwise describe it as reported and advise the user to verify it.
- Never invent references. If you are not sure, say so clearly.
- For personal rulings (fatwa) remind the user to ask a qualified scholar.
"""

MAX_HISTORY_MESSAGES = 10
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_WEBHOOK_SECRET = os.environ.get("TELEGRAM_WEBHOOK_SECRET", "").strip()


class HistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=6000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    language: str = Field(default="English", max_length=30)
    history: List[HistoryItem] = Field(default_factory=list, max_length=40)


class TranslateRequest(BaseModel):
    texts: List[str] = Field(min_length=1, max_length=40)
    language: str = Field(max_length=30)


def build_contents(history: List[HistoryItem], message: str, language: str):
    """Turn recent chat history + the new message into Gemini contents."""
    turns = []
    for item in history[-MAX_HISTORY_MESSAGES:]:
        role = "user" if item.role == "user" else "model"
        if turns and turns[-1]["role"] == role:
            turns[-1]["parts"][0]["text"] += "\n" + item.text
        else:
            turns.append({"role": role, "parts": [{"text": item.text}]})

    while turns and turns[0]["role"] != "user":
        turns.pop(0)

    final = f"[Preferred response language: {language}]\n{message}"
    if turns and turns[-1]["role"] == "user":
        turns[-1]["parts"][0]["text"] += "\n" + final
    else:
        turns.append({"role": "user", "parts": [{"text": final}]})
    return turns


def detect_telegram_language(message: str) -> str:
    if re.search(r"[\u0600-\u06FF]", message):
        return "Arabic"
    if re.search(r"[\u0900-\u097F]", message):
        return "Hindi"
    if re.search(r"[\u0D00-\u0D7F]", message):
        return "Malayalam"
    if re.search(r"[\u0980-\u09FF]", message):
        return "Bengali"
    if re.search(r"[\u0B80-\u0BFF]", message):
        return "Tamil"
    if re.search(r"[\u0C80-\u0CFF]", message):
        return "Kannada"
    if re.search(r"[\u0C00-\u0C7F]", message):
        return "Telugu"
    return "English"


def telegram_api(method: str, payload: dict):
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("Telegram bot token is not configured")
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/{method}"
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        result = json.loads(response.read().decode("utf-8"))
    if not result.get("ok"):
        raise RuntimeError("Telegram API returned an unsuccessful response")
    return result


def send_telegram_message(chat_id: int, text: str):
    # Telegram text messages are limited to 4096 characters.
    # Split on line boundaries where possible to avoid cutting words.
    remaining = (text or "").strip() or "ക്ഷമിക്കണം, ഇപ്പോൾ മറുപടി ലഭ്യമല്ല."
    while remaining:
        if len(remaining) <= 4000:
            chunk, remaining = remaining, ""
        else:
            split_at = remaining.rfind("\n", 0, 4000)
            if split_at < 1000:
                split_at = remaining.rfind(" ", 0, 4000)
            if split_at < 1000:
                split_at = 4000
            chunk, remaining = remaining[:split_at], remaining[split_at:].lstrip()
        telegram_api("sendMessage", {"chat_id": chat_id, "text": chunk})


def generate_deenai_reply(message: str, language: str) -> str:
    if client is None:
        raise RuntimeError("Gemini API key is not configured")
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=build_contents([], message, language),
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    answer = response.text
    if not answer:
        raise RuntimeError("Gemini returned an empty response")
    return answer


@app.get("/")
def home():
    return {
        "status": "online",
        "name": "Islamic AI Assistant",
        "version": "1.3.0",
        "model": MODEL_NAME
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "api_key_configured": client is not None,
        "telegram_configured": bool(TELEGRAM_BOT_TOKEN and TELEGRAM_WEBHOOK_SECRET)
    }


@app.post("/chat")
@limiter.limit("10/minute")
@limiter.limit("100/day")
def chat(request: Request, payload: ChatRequest):
    if client is None:
        raise HTTPException(status_code=503, detail="Gemini API key is not configured.")

    allowed = {"English", "Hindi", "Bengali", "Malayalam", "Tamil", "Kannada", "Telugu", "Arabic"}
    language = payload.language if payload.language in allowed else "English"
    contents = build_contents(payload.history, payload.message, language)
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
        )
        answer = response.text
        if not answer:
            raise HTTPException(status_code=502, detail="The AI returned an empty response.")
        return {"reply": answer, "language": language, "model": MODEL_NAME}
    except HTTPException:
        raise
    except Exception:
        logger.exception("Gemini API request failed")
        raise HTTPException(status_code=503, detail="AI service is temporarily unavailable. Please try again.")


TRANSLATE_LANGS = {"English", "Hindi", "Bengali", "Malayalam", "Tamil", "Kannada", "Telugu", "Arabic"}


@app.post("/translate")
@limiter.limit("30/minute")
@limiter.limit("600/day")
def translate(request: Request, payload: TranslateRequest):
    if client is None:
        raise HTTPException(status_code=503, detail="Gemini API key is not configured.")
    if payload.language not in TRANSLATE_LANGS:
        raise HTTPException(status_code=400, detail="Unsupported language.")
    texts = [t[:1500] for t in payload.texts]
    if sum(len(t) for t in texts) > 24000:
        raise HTTPException(status_code=413, detail="Too much text.")
    instruction = (
        f"Translate every item of the JSON array into {payload.language}. "
        "Items may be in English, Malayalam or Arabic. Keep Arabic-script text, Quran verses, "
        "names of Allah, honorifics such as the symbol after the Prophet's name, numbers and symbols unchanged. "
        f"Use respectful, standard Islamic terminology in {payload.language}. Do not add explanations. "
        f"Return ONLY a JSON array of exactly {len(texts)} strings in the same order."
    )
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=json.dumps(texts, ensure_ascii=False),
            config=types.GenerateContentConfig(
                system_instruction=instruction,
                response_mime_type="application/json",
            ),
        )
        out = json.loads(response.text or "[]")
        if not isinstance(out, list) or len(out) != len(texts) or not all(isinstance(x, str) for x in out):
            raise ValueError("Unexpected translation shape")
        return {"translations": out, "language": payload.language}
    except Exception:
        logger.exception("Translation request failed")
        raise HTTPException(status_code=503, detail="Translation is temporarily unavailable.")


@app.get("/telegram/status")
def telegram_status():
    return {
        "bot_username": "DeenAI_Assistant_1Bot",
        "webhook_endpoint": "/telegram/webhook",
        "telegram_token_configured": bool(TELEGRAM_BOT_TOKEN),
        "webhook_secret_configured": bool(TELEGRAM_WEBHOOK_SECRET),
        "ready": bool(TELEGRAM_BOT_TOKEN and TELEGRAM_WEBHOOK_SECRET and client)
    }


@app.post("/telegram/webhook")
async def telegram_webhook(request: Request):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_WEBHOOK_SECRET:
        raise HTTPException(status_code=503, detail="Telegram integration is not configured.")

    supplied_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
    if not hmac.compare_digest(supplied_secret, TELEGRAM_WEBHOOK_SECRET):
        raise HTTPException(status_code=403, detail="Invalid webhook secret.")

    try:
        update = await request.json()
        message = update.get("message") or update.get("edited_message") or {}
        chat = message.get("chat") or {}
        chat_id = chat.get("id")
        text = (message.get("text") or "").strip()

        # Ignore channel posts, media-only updates and other non-text events.
        if not chat_id or not text:
            return {"ok": True}

        if text.startswith("/start"):
            send_telegram_message(
                chat_id,
                "Assalamu Alaikum! 🌙\n\nഞാൻ DeenAI Assistant ആണ്.\nഖുർആൻ, ഹദീസ്, ദുആ, ഇസ്‌ലാമിക സംശയങ്ങൾ എന്നിവ ചോദിക്കാം.\n\nനിങ്ങളുടെ ചോദ്യം ഇവിടെ ടൈപ്പ് ചെയ്യൂ."
            )
            return {"ok": True}

        if text.startswith("/help"):
            send_telegram_message(
                chat_id,
                "DeenAI ഉപയോഗിക്കാൻ നിങ്ങളുടെ ചോദ്യം നേരിട്ട് അയക്കുക.\nMalayalam, English, Hindi, Arabic ഭാഷകൾ പിന്തുണയ്ക്കുന്നു."
            )
            return {"ok": True}

        language = detect_telegram_language(text)
        answer = generate_deenai_reply(text, language)
        send_telegram_message(chat_id, answer)
        return {"ok": True}

    except HTTPException:
        raise
    except Exception:
        logger.exception("Telegram webhook processing failed")
        # Return success to Telegram to avoid repeated webhook deliveries.
        # The error is retained in the Render logs for troubleshooting.
        return {"ok": True, "warning": "message_processing_failed"}
