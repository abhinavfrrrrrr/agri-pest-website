import json
import os
import sqlite3
from io import BytesIO
from typing import Optional

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image

app = FastAPI(title="Agriculture Pest Detection")

MODEL_PATH = "crop_disease_model.keras"
LABELS_PATH = "class_names.json"
DB_PATH = "remedies.db"
ADMIN_KEY = "admin123"
CONFIDENCE_THRESHOLD = 0.60

IMG_SIZE = (224, 224)

model = None
class_names: list[str] = []


def init_db() -> None:
  conn = sqlite3.connect(DB_PATH)
  cur = conn.cursor()
  cur.execute("""
        CREATE TABLE IF NOT EXISTS remedies (
            disease_name TEXT PRIMARY KEY,
            remedy_text TEXT NOT NULL
        )
        """)
  conn.commit()
  conn.close()


def get_remedy(disease_name: str) -> str:
  conn = sqlite3.connect(DB_PATH)
  cur = conn.cursor()
  cur.execute(
      "SELECT remedy_text FROM remedies WHERE disease_name = ?", (disease_name,)
  )
  row = cur.fetchone()
  conn.close()
  if row and row[0].strip():
    return row[0]
  return (
      "No custom remedy added yet. Open Admin (key: admin123) to add care and"
      " treatment guidance for this condition."
  )


def save_remedy(disease_name: str, remedy_text: str) -> None:
  conn = sqlite3.connect(DB_PATH)
  cur = conn.cursor()
  cur.execute(
      """
        INSERT INTO remedies (disease_name, remedy_text)
        VALUES (?, ?)
        ON CONFLICT(disease_name) DO UPDATE SET remedy_text = excluded.remedy_text
        """,
      (disease_name.strip(), remedy_text.strip()),
  )
  conn.commit()
  conn.close()


def load_artifacts() -> None:
  global model, class_names
  if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
      loaded = json.load(f)
      if isinstance(loaded, dict):
        if all(str(k).isdigit() for k in loaded.keys()):
          class_names = [loaded[str(i)] for i in range(len(loaded))]
        else:
          class_names = [
              k for k, _ in sorted(loaded.items(), key=lambda item: item[1])
          ]
      elif isinstance(loaded, list):
        class_names = [str(x) for x in loaded]

  if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)


@app.on_event("startup")
def startup_event() -> None:
  init_db()
  load_artifacts()


def prepare_image(image_bytes: bytes) -> np.ndarray:
  img = Image.open(BytesIO(image_bytes)).convert("RGB")
  img = img.resize(IMG_SIZE)
  # Keep values in [0, 255]; the model's first layer already rescales by 1/255
  arr = np.asarray(img, dtype=np.float32)
  return np.expand_dims(arr, axis=0)


@app.post("/api/predict")
async def predict_leaf(file: UploadFile = File(...)) -> JSONResponse:
  if model is None:
    raise HTTPException(
        status_code=500, detail="Model file crop_disease_model.keras was not found."
    )

  content = await file.read()
  if not content:
    raise HTTPException(status_code=400, detail="Uploaded image is empty.")

  try:
    batch = prepare_image(content)
    preds = model.predict(batch, verbose=0)
    probs = np.asarray(preds[0], dtype=np.float32)

    if (
        probs.min() < 0.0
        or probs.max() > 1.0
        or not np.isclose(np.sum(probs), 1.0, atol=0.05)
    ):
      exp_p = np.exp(probs - np.max(probs))
      probs = exp_p / np.sum(exp_p)

    top_indices = np.argsort(probs)[::-1][:3]
    top_3 = [
        {
            "label": (
                class_names[int(i)]
                if int(i) < len(class_names)
                else f"Class {int(i)}"
            ),
            "confidence": round(float(probs[int(i)]) * 100.0, 2),
        }
        for i in top_indices
    ]

    best = top_3[0]
    label = best["label"]
    confidence = best["confidence"]
    remedy = get_remedy(label)

    is_background = "background" in label.lower()
    is_low_conf = (confidence / 100.0) < CONFIDENCE_THRESHOLD
    needs_retake = bool(is_background or is_low_conf)

    warning = (
        "Low confidence or background detected—try taking a closer photo of"
        " just the affected leaf in bright, even light."
        if needs_retake
        else ""
    )

    return JSONResponse({
        "prediction": label,
        "confidence": confidence,
        "top_3": top_3,
        "warning": warning,
        "needs_retake": needs_retake,
        "remedy": remedy,
        "classes": class_names,
    })
  except Exception as exc:
    raise HTTPException(
        status_code=500, detail=f"Prediction failed: {exc}"
    ) from exc


@app.post("/api/remedy")
async def update_remedy(
    admin_key: str = Form(...),
    disease_name: str = Form(...),
    remedy_text: str = Form(...),
) -> JSONResponse:
  if admin_key != ADMIN_KEY:
    raise HTTPException(status_code=401, detail="Invalid Admin Key.")
  if not disease_name.strip() or not remedy_text.strip():
    raise HTTPException(
        status_code=400, detail="Please enter both condition name and remedy details."
    )

  save_remedy(disease_name, remedy_text)
  return JSONResponse({"status": "saved", "disease_name": disease_name.strip()})


@app.get("/api/remedies")
async def list_remedies(admin_key: Optional[str] = None) -> JSONResponse:
  if admin_key != ADMIN_KEY:
    raise HTTPException(status_code=401, detail="Invalid Admin Key.")
  conn = sqlite3.connect(DB_PATH)
  cur = conn.cursor()
  cur.execute(
      "SELECT disease_name, remedy_text FROM remedies ORDER BY disease_name ASC"
  )
  rows = [{"disease_name": r[0], "remedy_text": r[1]} for r in cur.fetchall()]
  conn.close()
  return JSONResponse({"remedies": rows, "classes": class_names})


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Agriculture Pest Detection</title>
  <style>
    :root {
      --bg-cream: #f7f9f4;
      --bg-blossom: #fdf7f8;
      --card-bg: #ffffff;
      --forest: #24523a;
      --leaf: #3c7a57;
      --sage-soft: #e7f0e9;
      --petal-soft: #f9e6ec;
      --petal-border: #efc9d5;
      --ink: #1f2d24;
      --muted: #5a6e62;
      --border: #d8e4da;
    }

    *, *::before, *::after { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at 10% 10%, var(--petal-soft) 0%, transparent 32%),
        radial-gradient(circle at 90% 15%, var(--sage-soft) 0%, transparent 36%),
        linear-gradient(180deg, var(--bg-cream) 0%, var(--bg-blossom) 100%);
      min-height: 100vh;
      padding: 20px 14px 48px;
    }

    .container {
      max-width: 780px;
      margin: 0 auto;
    }

    .hero {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 22px;
      padding: 22px 24px;
      box-shadow: 0 10px 28px rgba(36, 82, 58, 0.07);
      position: relative;
      overflow: hidden;
    }

    .hero::after {
      content: "🌸 🌿 🌼";
      position: absolute;
      right: 18px;
      top: 14px;
      font-size: 1.15rem;
      opacity: 0.75;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: var(--sage-soft);
      color: var(--forest);
      border: 1px solid var(--border);
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 600;
      margin-bottom: 10px;
    }

    h1 {
      margin: 0 0 6px;
      font-size: 1.85rem;
      color: var(--forest);
      letter-spacing: -0.01em;
    }

    .subtitle {
      margin: 0;
      color: var(--muted);
      font-size: 0.98rem;
    }

    .tabs {
      display: flex;
      gap: 10px;
      margin: 18px 0;
    }

    .tab-btn {
      flex: 1;
      padding: 12px 16px;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: var(--card-bg);
      color: var(--forest);
      font-weight: 700;
      font-size: 0.98rem;
      cursor: pointer;
      transition: all 0.2s ease;
    }

    .tab-btn.active {
      background: var(--forest);
      color: #ffffff;
      border-color: var(--forest);
      box-shadow: 0 6px 16px rgba(36, 82, 58, 0.18);
    }

    .panel {
      display: none;
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 22px;
      padding: 22px;
      box-shadow: 0 10px 26px rgba(36, 82, 58, 0.06);
    }

    .panel.active {
      display: block;
    }

    .upload-box {
      border: 2px dashed #9fc0a9;
      background: var(--sage-soft);
      border-radius: 16px;
      padding: 22px;
      text-align: center;
      margin-bottom: 16px;
    }

    .floral-note {
      background: var(--petal-soft);
      border: 1px solid var(--petal-border);
      color: var(--ink);
      padding: 10px 14px;
      border-radius: 12px;
      font-size: 0.9rem;
      margin-bottom: 16px;
    }

    input[type="file"],
    input[type="password"],
    input[type="text"],
    select,
    textarea {
      width: 100%;
      padding: 11px 13px;
      border-radius: 12px;
      border: 1px solid #c5d6c9;
      font-size: 0.96rem;
      font-family: inherit;
      background: #fff;
      color: var(--ink);
      margin-top: 6px;
      margin-bottom: 14px;
    }

    textarea {
      min-height: 96px;
      resize: vertical;
    }

    .btn-primary {
      background: linear-gradient(135deg, var(--leaf), var(--forest));
      color: #fff;
      border: none;
      padding: 12px 20px;
      border-radius: 12px;
      font-weight: 700;
      font-size: 0.98rem;
      cursor: pointer;
      width: 100%;
    }

    .btn-secondary {
      background: var(--sage-soft);
      color: var(--forest);
      border: 1px solid var(--border);
      padding: 10px 16px;
      border-radius: 12px;
      font-weight: 700;
      cursor: pointer;
      margin-bottom: 14px;
    }

    .preview-img {
      max-width: 240px;
      max-height: 240px;
      border-radius: 14px;
      margin: 12px auto 0;
      display: none;
      object-fit: cover;
      border: 2px solid #fff;
      box-shadow: 0 6px 16px rgba(0,0,0,0.1);
    }

    .result-card {
      margin-top: 18px;
      padding: 18px;
      border-radius: 16px;
      background: #f9fcf9;
      border: 1px solid var(--border);
      display: none;
    }

    .warning-box {
      margin-top: 10px;
      padding: 10px 12px;
      border-radius: 10px;
      background: #fff4e5;
      border: 1px solid #f0c27b;
      color: #7a4900;
      font-size: 0.9rem;
      display: none;
    }

    .top3-box {
      margin-top: 12px;
      padding: 12px 14px;
      border-radius: 12px;
      background: var(--sage-soft);
      font-size: 0.92rem;
    }

    .top3-box ul {
      margin: 6px 0 0;
      padding-left: 20px;
    }

    .remedy-box {
      margin-top: 12px;
      padding: 14px;
      border-radius: 12px;
      background: var(--petal-soft);
      border: 1px solid var(--petal-border);
      white-space: pre-line;
    }

    .remedy-item {
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 12px 14px;
      margin-bottom: 10px;
      background: #fbfdfb;
    }

    .status-msg {
      margin-top: 10px;
      font-weight: 600;
      font-size: 0.93rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <header class="hero">
      <div class="badge">🌿 Botanical Crop Care</div>
      <h1>Agriculture Pest Detection</h1>
      <p class="subtitle">Upload a crop leaf photo in the Scanner to check its condition and view care remedies.</p>
    </header>

    <div class="tabs">
      <button class="tab-btn active" id="tab-scanner" onclick="switchTab('scanner')">🍃 Scanner</button>
      <button class="tab-btn" id="tab-admin" onclick="switchTab('admin')">🌷 Admin</button>
    </div>

    <section class="panel active" id="panel-scanner">
      <div class="floral-note">
        🌸 Tip: Use a clear, well-lit photo of a single leaf for the most accurate scan.
      </div>
      <form id="scanForm" onsubmit="runScan(event)">
        <div class="upload-box">
          <label for="leafFile"><strong>Choose Leaf Image</strong></label>
          <input type="file" id="leafFile" name="file" accept="image/*" required onchange="previewLeaf(event)" />
          <img id="previewImg" class="preview-img" alt="Selected leaf preview" />
        </div>
        <button type="submit" class="btn-primary" id="scanBtn">Scan Leaf</button>
      </form>

      <div class="result-card" id="resultCard">
        <h2 style="margin:0 0 6px; color:var(--forest);" id="predLabel"></h2>
        <div style="color:var(--muted); font-size:0.92rem;" id="predConf"></div>
        <div class="warning-box" id="predWarning"></div>
        <div class="top3-box">
          <strong>Top 3 Matches:</strong>
          <ul id="top3List"></ul>
        </div>
        <div class="remedy-box">
          <strong>🌼 Remedy & Care Notes:</strong>
          <div id="predRemedy" style="margin-top:6px;"></div>
        </div>
      </div>
      <div class="status-msg" id="scanStatus"></div>
    </section>

    <section class="panel" id="panel-admin">
      <h2 style="margin:0 0 10px; color:var(--forest);">Admin Remedy Manager</h2>
      <p style="margin:0 0 14px; color:var(--muted); font-size:0.93rem;">
        Enter the Admin Key to add or edit remedies for detected leaf conditions.
      </p>

      <label for="adminKey"><strong>Admin Key</strong></label>
      <input type="password" id="adminKey" placeholder="Enter Admin Key" />

      <button type="button" class="btn-secondary" onclick="loadRemedies()">Load Saved Remedies & Classes</button>

      <form onsubmit="saveRemedyForm(event)">
        <label for="diseaseName"><strong>Condition / Class Name (Edit Remedy)</strong></label>
        <input type="text" id="diseaseName" list="classSuggestions" placeholder="e.g., Tomato Late Blight" required />
        <datalist id="classSuggestions"></datalist>

        <label for="remedyText"><strong>Remedy Instructions</strong></label>
        <textarea id="remedyText" placeholder="Enter recommended treatment, spray, or cultural care..." required></textarea>

        <button type="submit" class="btn-primary">Save Remedy</button>
      </form>

      <div class="status-msg" id="adminStatus"></div>
      <div id="remediesList" style="margin-top:16px;"></div>
    </section>
  </div>

  <script>
    function switchTab(tab) {
      document.getElementById("tab-scanner").classList.toggle("active", tab === "scanner");
      document.getElementById("tab-admin").classList.toggle("active", tab === "admin");
      document.getElementById("panel-scanner").classList.toggle("active", tab === "scanner");
      document.getElementById("panel-admin").classList.toggle("active", tab === "admin");
    }

    function previewLeaf(event) {
      const file = event.target.files[0];
      const img = document.getElementById("previewImg");
      if (!file) {
        img.style.display = "none";
        return;
      }
      img.src = URL.createObjectURL(file);
      img.style.display = "block";
    }

    async function runScan(event) {
      event.preventDefault();
      const input = document.getElementById("leafFile");
      const status = document.getElementById("scanStatus");
      const card = document.getElementById("resultCard");
      const btn = document.getElementById("scanBtn");

      if (!input.files.length) return;

      const formData = new FormData();
      formData.append("file", input.files[0]);

      btn.disabled = true;
      btn.textContent = "Scanning...";
      status.textContent = "";

      try {
        const res = await fetch("/api/predict", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Could not analyze leaf.");
        }
        document.getElementById("predLabel").textContent = "🌿 " + data.prediction;
        document.getElementById("predConf").textContent = "Confidence: " + data.confidence + "%";

        const warnEl = document.getElementById("predWarning");
        if (data.warning) {
          warnEl.textContent = data.warning;
          warnEl.style.display = "block";
        } else {
          warnEl.style.display = "none";
        }

        const top3El = document.getElementById("top3List");
        top3El.innerHTML = "";
        (data.top_3 || []).forEach((item) => {
          const li = document.createElement("li");
          li.textContent = `${item.label} (${item.confidence}%)`;
          top3El.appendChild(li);
        });

        document.getElementById("predRemedy").textContent = data.remedy;
        card.style.display = "block";
      } catch (err) {
        card.style.display = "none";
        status.style.color = "#9e2a2b";
        status.textContent = err.message;
      } finally {
        btn.disabled = false;
        btn.textContent = "Scan Leaf";
      }
    }

    async function loadRemedies() {
      const key = document.getElementById("adminKey").value;
      const status = document.getElementById("adminStatus");
      const listEl = document.getElementById("remediesList");
      const dl = document.getElementById("classSuggestions");

      status.style.color = "var(--forest)";
      status.textContent = "Loading...";

      try {
        const res = await fetch("/api/remedies?admin_key=" + encodeURIComponent(key));
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Unauthorized");
        }

        dl.innerHTML = "";
        (data.classes || []).forEach((cls) => {
          const opt = document.createElement("option");
          opt.value = cls;
          dl.appendChild(opt);
        });

        listEl.innerHTML = "";
        if (!data.remedies.length) {
          listEl.innerHTML = "<p style='color:var(--muted)'>No remedies saved yet.</p>";
        } else {
          data.remedies.forEach((item) => {
            const div = document.createElement("div");
            div.className = "remedy-item";
            div.innerHTML = `<strong>${escapeHtml(item.disease_name)}</strong><div style="margin-top:4px;white-space:pre-line;">${escapeHtml(item.remedy_text)}</div>`;
            listEl.appendChild(div);
          });
        }
        status.textContent = "Loaded remedies.";
      } catch (err) {
        status.style.color = "#9e2a2b";
        status.textContent = err.message;
      }
    }

    async function saveRemedyForm(event) {
      event.preventDefault();
      const key = document.getElementById("adminKey").value;
      const name = document.getElementById("diseaseName").value;
      const text = document.getElementById("remedyText").value;
      const status = document.getElementById("adminStatus");

      const formData = new FormData();
      formData.append("admin_key", key);
      formData.append("disease_name", name);
      formData.append("remedy_text", text);

      try {
        const res = await fetch("/api/remedy", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Failed to save remedy.");
        }
        status.style.color = "var(--forest)";
        status.textContent = "Saved remedy for " + data.disease_name + ".";
        await loadRemedies();
      } catch (err) {
        status.style.color = "#9e2a2b";
        status.textContent = err.message;
      }
    }

    function escapeHtml(str) {
      return String(str)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def home() -> HTMLResponse:
  return HTMLResponse(content=HTML_PAGE)
