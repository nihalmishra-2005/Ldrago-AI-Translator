# 🐉 Ldrago — AI-Based Language Translation System

Ldrago is a full-stack, self-hosted machine translation platform. It pairs a
FastAPI backend running Meta's **facebook/m2m100_418M** multilingual model
with a premium, glassmorphic single-page frontend — so you can translate
between 20+ languages entirely on your own machine, no external translation
API required.

---

## ✨ Features

- [x] **Direct many-to-many translation** across 20 languages (English, Hindi,
      Spanish, French, German, Chinese, Japanese, Russian, Arabic, Portuguese,
      Italian, Korean, Bengali, Urdu, Tamil, Telugu, Marathi, Gujarati, Punjabi, Dutch)
- [x] **Singleton model loading** — the ~1.9 GB model loads once at startup, not per-request
- [x] **FastAPI backend** with async endpoints, CORS, request validation, and centralized exception handling
- [x] **Dual-pane glassmorphism UI** — dark aurora-gradient theme with glowing violet/cyan accents
- [x] **Live character counter** (0 / 5,000) with over-limit warning state
- [x] **One-click Copy to Clipboard** and **Text-to-Speech playback** of translated output
- [x] **Language swap** control with an animated signature ring that comes alive while translating
- [x] **Live backend health indicator** in the UI (online / loading / unreachable)
- [x] **CPU and GPU support** — automatically uses CUDA if available, falls back to CPU
- [x] Clean, dependency-pinned `requirements.txt` for reproducible installs

---

## 🏗️ Project Structure

Everything lives in a single flat folder — no nested backend/frontend split:

```
Ldrago/
├── main.py             # FastAPI app, model loading, /api routes
├── requirements.txt    # Backend dependencies
├── index.html          # Single-file premium UI (Tailwind + vanilla JS)
├── README.md
└── .gitignore
```

---

## ⚙️ Requirements

- Python 3.10+
- ~4 GB free disk space (model weights + dependencies)
- pip

---

## 🚀 Installation

### 1. Clone / unzip the project

```bash
cd Ldrago
```

### 2. Create and activate a virtual environment

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> First install downloads PyTorch and Transformers — this can take several minutes
> depending on your connection.

---

## ▶️ Running the Project

### Start the backend (FastAPI)

From inside the `Ldrago/` folder:

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

On first startup, Ldrago downloads `facebook/m2m100_418M` from the Hugging
Face Hub (cached afterwards in `~/.cache/huggingface`) and loads it once into
memory. Look for:

```
Loading Ldrago translation model: facebook/m2m100_418M ...
Model loaded successfully on device=cpu in 12.34s
```

The API is now live at `http://127.0.0.1:8000`, with interactive docs at
`http://127.0.0.1:8000/docs`.

### Open the frontend

`index.html` is a static file in the same folder — no build step required.
Just double-click it to open in your browser, or serve it locally:

```bash
python -m http.server 5500
```

Then visit `http://127.0.0.1:5500/index.html`. Make sure the backend (port
8000) is running at the same time — `index.html` calls it directly at
`http://127.0.0.1:8000`.

---

## 📡 API Reference

### `POST /api/translate`

**Request**
```json
{
  "text": "Hello, how are you?",
  "source_lang": "en",
  "target_lang": "hi"
}
```

**Response**
```json
{
  "translated_text": "नमस्ते, आप कैसे हैं?",
  "source_lang": "en",
  "target_lang": "hi",
  "processing_time_ms": 184.32
}
```

**Error response** (e.g. empty text, unsupported language)
```json
{
  "detail": "Text cannot be empty or whitespace-only."
}
```

### `GET /api/languages`
Returns the map of supported language codes → display names.

### `GET /api/health`
Returns model/device status, useful for the frontend's live status indicator:
```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "cpu",
  "model_name": "facebook/m2m100_418M"
}
```

---

## 🧠 Design Notes

- **Why m2m100_418M?** It performs direct translation between any pair of its
  100 supported languages without pivoting through English, which improves
  quality and cuts latency roughly in half versus chained bilingual models.
- **Why a startup event instead of lazy first-request loading?** It keeps
  request latency predictable — the (slow) model load happens once during
  `uvicorn` boot, not on whichever user happens to hit the API first.

---

## 🔧 Performance & Scaling Improvements

These are natural next steps if you want to take Ldrago toward production:

- **Redis caching** — cache `(text, source_lang, target_lang)` → translation
  pairs to skip re-running inference on repeated phrases (common in chat
  and support-ticket use cases).
- **Batch inference endpoint** — accept a list of strings and translate them
  in a single forward pass for higher throughput.
- **Quantization** — convert the model to INT8 (via `bitsandbytes` or
  ONNX Runtime) to cut memory footprint and CPU latency significantly.
- **GPU worker pool** — run multiple model replicas behind a queue
  (e.g. Celery + Redis, or a dedicated inference server like Triton) to serve
  concurrent requests without blocking.
- **Rate limiting & auth** — add API-key based rate limiting (e.g. `slowapi`)
  before exposing this publicly.
- **Streaming responses** — for longer documents, stream translated chunks
  back to the client as they're generated instead of waiting for the full text.

---

## 📄 License

This project is provided as-is for learning and portfolio purposes. The
underlying `facebook/m2m100_418M` model is distributed by Meta AI under its
own license on the Hugging Face Hub — review it before commercial use.

---

Built with FastAPI, Hugging Face Transformers, and Tailwind CSS.
