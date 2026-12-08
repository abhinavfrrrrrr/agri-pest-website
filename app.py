from contextlib import asynccontextmanager
import json
import os
from io import BytesIO

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image

MODEL_PATH = "crop_disease_model.keras"
LABELS_PATH = "class_names.json"
CONFIDENCE_THRESHOLD = 0.60
IMG_SIZE = (224, 224)

model = None
class_names: list[str] = []


def format_label(raw_label: str) -> str:
  # Turns "Tomato___Tomato_Yellow_Leaf_Curl_Virus" into "Tomato — Tomato Yellow Leaf Curl Virus"
  cleaned = raw_label.replace("___", " — ").replace("_", " ")
  return " ".join(cleaned.split())


def load_artifacts() -> None:
  global model, class_names
  loaded_names: list[str] = []
  if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
      loaded = json.load(f)
      if isinstance(loaded, dict):
        if all(str(k).isdigit() for k in loaded.keys()):
          loaded_names = [loaded[str(i)] for i in range(len(loaded))]
        else:
          loaded_names = [
              k for k, _ in sorted(loaded.items(), key=lambda item: item[1])
          ]
      elif isinstance(loaded, list):
        loaded_names = [str(x) for x in loaded]
  class_names = loaded_names

  if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
  else:
    model = None


@asynccontextmanager
async def lifespan(_: FastAPI):
  load_artifacts()
  yield


app = FastAPI(title="Agriculture Pest Detection", lifespan=lifespan)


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

    num_top = min(3, len(probs))
    top_indices = np.argsort(probs)[::-1][:num_top]
    top_3 = [
        {
            "label": format_label(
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
    })
  except HTTPException:
    raise
  except Exception as exc:
    raise HTTPException(
        status_code=500, detail=f"Prediction failed: {exc}"
    ) from exc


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

    html, body {
      margin: 0;
      padding: 0;
      width: 100%;
      overflow-x: hidden;
    }

    body {
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at 10% 10%, var(--petal-soft) 0%, transparent 32%),
        radial-gradient(circle at 90% 15%, var(--sage-soft) 0%, transparent 36%),
        linear-gradient(180deg, var(--bg-cream) 0%, var(--bg-blossom) 100%);
      min-height: 100vh;
      padding: 16px 12px 44px;
    }

    .container {
      width: 100%;
      max-width: 720px;
      margin: 0 auto;
    }

    .hero {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 20px;
      box-shadow: 0 10px 28px rgba(36, 82, 58, 0.07);
      position: relative;
      overflow: hidden;
    }

    .hero::after {
      content: "🌸 🌿 🌼";
      position: absolute;
      right: 16px;
      top: 14px;
      font-size: 1.05rem;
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
      font-size: 0.8rem;
      font-weight: 600;
      margin-bottom: 10px;
    }

    h1 {
      margin: 0 0 6px;
      font-size: 1.65rem;
      color: var(--forest);
      letter-spacing: -0.01em;
    }

    .subtitle {
      margin: 0;
      color: var(--muted);
      font-size: 0.94rem;
      line-height: 1.4;
    }

    .panel {
      margin-top: 16px;
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 18px;
      box-shadow: 0 10px 26px rgba(36, 82, 58, 0.06);
    }

    .upload-box {
      border: 2px dashed #9fc0a9;
      background: var(--sage-soft);
      border-radius: 16px;
      padding: 16px;
      text-align: center;
      margin-bottom: 14px;
      overflow: hidden;
    }

    .floral-note {
      background: var(--petal-soft);
      border: 1px solid var(--petal-border);
      color: var(--ink);
      padding: 10px 12px;
      border-radius: 12px;
      font-size: 0.88rem;
      line-height: 1.4;
      margin-bottom: 14px;
    }

    input[type="file"] {
      width: 100%;
      max-width: 100%;
      padding: 10px;
      border-radius: 12px;
      border: 1px solid #c5d6c9;
      font-size: 0.92rem;
      font-family: inherit;
      background: #fff;
      color: var(--ink);
      margin-top: 8px;
      margin-bottom: 6px;
    }

    .btn-primary {
      background: linear-gradient(135deg, var(--leaf), var(--forest));
      color: #fff;
      border: none;
      padding: 13px 18px;
      border-radius: 12px;
      font-weight: 700;
      font-size: 0.98rem;
      cursor: pointer;
      width: 100%;
    }

    .preview-img {
      width: 100%;
      max-width: 220px;
      max-height: 220px;
      border-radius: 14px;
      margin: 12px auto 0;
      display: none;
      object-fit: cover;
      border: 2px solid #fff;
      box-shadow: 0 6px 16px rgba(0, 0, 0, 0.1);
    }

    .result-card {
      margin-top: 16px;
      padding: 16px;
      border-radius: 16px;
      background: #f9fcf9;
      border: 1px solid var(--border);
      display: none;
      overflow-wrap: break-word;
      word-break: break-word;
    }

    #predLabel {
      margin: 0 0 6px;
      color: var(--forest);
      font-size: 1.25rem;
      line-height: 1.35;
      overflow-wrap: break-word;
      word-break: break-word;
    }

    .warning-box {
      margin-top: 10px;
      padding: 10px 12px;
      border-radius: 10px;
      background: #fff4e5;
      border: 1px solid #f0c27b;
      color: #7a4900;
      font-size: 0.88rem;
      line-height: 1.4;
      display: none;
    }

    .top3-box {
      margin-top: 12px;
      padding: 12px;
      border-radius: 12px;
      background: var(--sage-soft);
      font-size: 0.9rem;
    }

    .top3-box ul {
      margin: 6px 0 0;
      padding-left: 18px;
    }

    .top3-box li {
      margin-bottom: 4px;
      line-height: 1.35;
      overflow-wrap: break-word;
      word-break: break-word;
    }

    .status-msg {
      margin-top: 10px;
      font-weight: 600;
      font-size: 0.92rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <header class="hero">
      <div class="badge">🌿 Botanical Crop Care</div>
      <h1>Agriculture Pest Detection</h1>
      <p class="subtitle">Upload a crop leaf photo to identify its condition.</p>
    </header>

    <section class="panel" id="panel-scanner">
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
        <h2 id="predLabel"></h2>
        <div style="color:var(--muted); font-size:0.92rem;" id="predConf"></div>
        <div class="warning-box" id="predWarning"></div>
        <div class="top3-box">
          <strong>Top 3 Matches:</strong>
          <ul id="top3List"></ul>
        </div>
      </div>
      <div class="status-msg" id="scanStatus"></div>
    </section>
  </div>

  <script>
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
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def home() -> HTMLResponse:
  return HTMLResponse(content=HTML_PAGE)
