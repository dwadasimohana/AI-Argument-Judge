# ⚖️ AI Argument Judge ("Am I the A-hole?")

An end-to-end NLP & Computer Vision web application that extracts mobile chat conversations from screenshots, detects toxic or manipulative behavior per message, and delivers an impartial **AITA** verdict (**NTA**, **YTA**, **ESH**, or **NAH**) with constructive communication tips—running 100% locally with zero external API keys.

## Architecture
1. **Stage 1 — OCR & Speaker Diarization (`ocr_extractor.py`):** Uses `EasyOCR` and bounding-box spatial geometry to separate left-aligned bubbles from right-aligned bubbles (`You`) while filtering status-bar noise and quoted reply previews.
2. **Stage 2 — Hybrid NLP & LLM Judge (`analyzer.py`):**
   - **Message-Level Toxicity Classifier:** `unitary/toxic-bert` scores every message and flags insults, threats, or hostility.
   - **Verdict Generator:** `Qwen/Qwen2.5-1.5B-Instruct` evaluates full conversational context (including English and Tenglish) alongside NLP flags to output a structured verdict and de-escalation tips.
3. **Stage 3 — Full-Stack Web App (`main.py`):** FastAPI backend serving an interactive HTML/JS interface and `/analyze` REST endpoint.

## Setup & Run Locally
```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```
## 🚀 Live Demo & Quick Run
* **Live Preview (Active Session):** [AI Argument Judge Web App](https://YOUR-LINK.trycloudflare.com) *(https://red-surrounding-florence-indexes.trycloudflare.com)*
* **Run in Google Colab (Zero Local Setup):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dwadasimohana/AI-Argument-Judge/blob/main/Untitled1.ipynb)
*
