"""
Ldrago - AI-Based Language Translation System
Core FastAPI backend.

Serves translation requests using Meta's facebook/m2m100_418M model
via Hugging Face Transformers. The model is loaded exactly once at
startup (singleton pattern) so repeated API calls do not pay the
model-load cost on every request.
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ldrago")

MODEL_NAME = "facebook/m2m100_418M"
MAX_TEXT_LENGTH = 5000

# Languages supported out-of-the-box by m2m100_418M (subset shown to the UI;
# the model itself supports 100 languages).
SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "zh": "Chinese",
    "ja": "Japanese",
    "ru": "Russian",
    "ar": "Arabic",
    "pt": "Portuguese",
    "it": "Italian",
    "ko": "Korean",
    "bn": "Bengali",
    "ur": "Urdu",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "nl": "Dutch",
}


class ModelState:
    """Singleton-style holder for the loaded model/tokenizer."""

    model = None
    tokenizer = None
    device: str = "cpu"
    loaded: bool = False
    load_error: Optional[str] = None


state = ModelState()


def load_model() -> None:
    """Load the M2M100 model + tokenizer exactly once."""
    if state.loaded:
        return

    from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

    logger.info("Loading Ldrago translation model: %s ...", MODEL_NAME)
    start = time.time()

    state.device = "cuda" if torch.cuda.is_available() else "cpu"
    state.tokenizer = M2M100Tokenizer.from_pretrained(MODEL_NAME)
    state.model = M2M100ForConditionalGeneration.from_pretrained(MODEL_NAME).to(state.device)
    state.model.eval()

    state.loaded = True
    logger.info(
        "Model loaded successfully on device=%s in %.2fs", state.device, time.time() - start
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load the model once. If it fails, keep serving the API but
    # translation requests will return a clear 503 instead of crashing boot.
    try:
        load_model()
    except Exception as exc:  # noqa: BLE001
        state.load_error = str(exc)
        logger.error("Model failed to load at startup: %s", exc)
    yield
    logger.info("Ldrago backend shutting down.")


app = FastAPI(
    title="Ldrago - AI Translation Engine",
    description="AI-based multilingual translation API powered by facebook/m2m100_418M",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class TranslationRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH)
    source_lang: str = Field(..., min_length=2, max_length=5, examples=["en"])
    target_lang: str = Field(..., min_length=2, max_length=5, examples=["hi"])

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Text cannot be empty or whitespace-only.")
        return v

    @field_validator("source_lang", "target_lang")
    @classmethod
    def lang_supported(cls, v: str) -> str:
        code = v.lower().strip()
        if code not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language code '{v}'.")
        return code


class TranslationResponse(BaseModel):
    translated_text: str
    source_lang: str
    target_lang: str
    processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    model_name: str


# ---------------------------------------------------------------------------
# Exception handling
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please try again later."},
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", tags=["Meta"])
async def root():
    return {
        "project": "Ldrago",
        "description": "AI-Based Language Translation System",
        "docs": "/docs",
    }


@app.get("/api/health", response_model=HealthResponse, tags=["Meta"])
async def health():
    return HealthResponse(
        status="ok" if state.loaded else "model_unavailable",
        model_loaded=state.loaded,
        device=state.device,
        model_name=MODEL_NAME,
    )


@app.get("/api/languages", tags=["Meta"])
async def get_languages():
    return {"languages": SUPPORTED_LANGUAGES}


@app.post("/api/translate", response_model=TranslationResponse, tags=["Translation"])
async def translate_text(request: TranslationRequest):
    if not state.loaded or state.model is None or state.tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail=f"Translation model is not ready. {state.load_error or ''}".strip(),
        )

    if request.source_lang == request.target_lang:
        return TranslationResponse(
            translated_text=request.text,
            source_lang=request.source_lang,
            target_lang=request.target_lang,
            processing_time_ms=0.0,
        )

    start = time.time()
    try:
        state.tokenizer.src_lang = request.source_lang
        encoded_input = state.tokenizer(request.text, return_tensors="pt").to(state.device)

        with torch.no_grad():
            generated_tokens = state.model.generate(
                **encoded_input,
                forced_bos_token_id=state.tokenizer.get_lang_id(request.target_lang),
                max_length=512,
            )

        result = state.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        elapsed_ms = (time.time() - start) * 1000

        return TranslationResponse(
            translated_text=result,
            source_lang=request.source_lang,
            target_lang=request.target_lang,
            processing_time_ms=round(elapsed_ms, 2),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Translation failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Translation failed: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
