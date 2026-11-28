import os
import shutil
import tempfile
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

from ocr_extractor import extract_chat_conversation
from analyzer import generate_verdict

app = FastAPI(title="AI Argument Judge", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HTML_UI = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Argument Judge (AITA)</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc; max-width: 760px; margin: 40px auto; padding: 0 20px; }
    .card { background: #1e293b; border-radius: 12px; padding: 24px; margin-bottom: 20px; box-shadow: 0 4px 20px rgba(0,0,0,0.3); }
    h1 { margin-top: 0; color: #38bdf8; }
    input[type="file"] { margin: 12px 0; display: block; }
    button { background: #38bdf8; color: #0f172a; border: none; padding: 12px 20px; border-radius: 8px; font-weight: 700; cursor: pointer; font-size: 15px; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .verdict-badge { display: inline-block; font-size: 28px; font-weight: 800; padding: 8px 18px; border-radius: 8px; background: #f43f5e; color: white; }
    .verdict-NAH, .verdict-NTA { background: #10b981; }
    .verdict-ESH { background: #f59e0b; }
    .msg { background: #334155; padding: 12px 16px; border-radius: 8px; margin: 10px 0; }
    .msg.you { border-left: 4px solid #38bdf8; }
    .msg.other { border-left: 4px solid #94a3b8; }
    .tag { background: #ef4444; color: white; font-size: 12px; padding: 2px 8px; border-radius: 999px; margin-left: 8px; }
    .spinner { display: none; margin-top: 12px; color: #94a3b8; }
  </style>
</head>
<body>
  <div class="card">
    <h1>⚖️ AI Argument Judge</h1>
    <p>Upload a mobile chat screenshot to extract messages, detect toxicity, and get an impartial AITA verdict.</p>
    <input type="file" id="imageInput" accept="image/*" />
    <button id="analyzeBtn" onclick="analyzeChat()">Analyze Screenshot</button>
    <div class="spinner" id="loader">⏳ Extracting text with EasyOCR & analyzing conflict...</div>
  </div>
  <div id="results"></div>

  <script>
    async function analyzeChat() {
      const fileInput = document.getElementById('imageInput');
      if (!fileInput.files.length) return alert('Please select a screenshot first.');

      const btn = document.getElementById('analyzeBtn');
      const loader = document.getElementById('loader');
      const resultsDiv = document.getElementById('results');

      btn.disabled = true;
      loader.style.display = 'block';
      resultsDiv.innerHTML = '';

      const formData = new FormData();
      formData.append('file', fileInput.files[0]);

      try {
        const res = await fetch('/analyze', { method: 'POST', body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Analysis failed');

        const v = data.judge_verdict;
        let tipsHtml = (v.communication_tips || []).map(t => `<li>${t}</li>`).join('');
        let chatHtml = data.nlp_analysis.map(m => {
          const cls = m.speaker === 'You' ? 'you' : 'other';
          const flags = m.flagged_behaviors.length ? `<span class="tag">${m.flagged_behaviors.join(', ')}</span>` : '';
          return `<div class="msg ${cls}"><strong>${m.speaker}</strong> (Toxicity: ${m.toxicity_score})${flags}<p style="margin:6px 0 0">${m.message}</p></div>`;
        }).join('');

        resultsDiv.innerHTML = `
          <div class="card">
            <span class="verdict-badge verdict-${v.verdict}">${v.verdict}</span>
            <p><strong>Primary Instigator:</strong> ${v.primary_instigator}</p>
            <p><strong>Reasoning:</strong> ${v.reasoning}</p>
            <p><strong>Communication Tips:</strong></p>
            <ul>${tipsHtml}</ul>
          </div>
          <div class="card">
            <h3>Extracted Conversation & NLP Breakdown</h3>
            ${chatHtml}
          </div>
        `;
      } catch (err) {
        resultsDiv.innerHTML = `<div class="card" style="color:#f87171;">Error: ${err.message}</div>`;
      } finally {
        btn.disabled = false;
        loader.style.display = 'none';
      }
    }
  </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML_UI

@app.post("/analyze")
async def analyze_screenshot(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    suffix = os.path.splitext(file.filename)[1] or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        conversation = extract_chat_conversation(tmp_path)
        if not conversation:
            raise HTTPException(status_code=422, detail="No readable chat messages found in image.")
        analysis = generate_verdict(conversation)
        return {"conversation": conversation, **analysis}
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
