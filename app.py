import io
import json
import os
import sqlite3
from datetime import datetime
from typing import Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel

app = FastAPI(title="Agri Pest Detection")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- YOUR AI MODEL SETTINGS (Plug in when ready) ---
MODEL_PATH = os.getenv("MODEL_PATH", "model/crop_disease_model.keras")
LABELS_PATH = os.getenv("LABELS_PATH", "model/class_names.json")
DB_PATH = os.getenv("DB_PATH", "agri_pest.db")
ADMIN_KEY = os.getenv("ADMIN_KEY", "admin123")
IMG_SIZE = 224

ai_model = None
class_names = [
    "Healthy Leaf",
    "Leaf Blight",
    "Powdery Mildew",
    "Leaf Spot",
    "Rust",
]

if os.path.exists(MODEL_PATH):
    try:
        import tensorflow as tf
        ai_model = tf.keras.models.load_model(MODEL_PATH)
        if os.path.exists(LABELS_PATH):
            with open(LABELS_PATH, "r", encoding="utf-8") as f:
                loaded_labels = json.load(f)
                if isinstance(loaded_labels, list) and len(loaded_labels) > 0:
                    class_names = loaded_labels
        print("Loaded trained AI model successfully.")
    except Exception as e:
        print(f"Model load skipped (running in demo mode): {e}")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS remedies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            disease_name TEXT UNIQUE NOT NULL,
            symptoms TEXT DEFAULT '',
            organic_treatment TEXT DEFAULT '',
            chemical_treatment TEXT DEFAULT '',
            updated_at TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS scan_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            predicted_disease TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    now = datetime.utcnow().isoformat()
    defaults = {
        "Healthy Leaf": (
            "Vibrant green foliage with no spots, curling, or pest damage.",
            "Maintain normal watering, sunlight, and soil fertility.",
            "No chemical spray needed.",
        ),
        "Leaf Blight": (
            "Brown or tan lesions spreading across leaf margins or veins.",
            "Prune infected leaves, avoid overhead watering, and improve airflow.",
            "Apply recommended protective fungicide per local agricultural guidance.",
        ),
        "Powdery Mildew": (
            "White or gray powdery patches coating leaves, stems, or buds.",
            "Improve air circulation, reduce shade, and spray diluted neem or potassium bicarbonate.",
            "Use labeled sulfur or systemic fungicide if severe.",
        ),
        "Leaf Spot": (
            "Small circular spots with dark borders or yellow halos on leaves.",
            "Remove fallen debris and space plants properly for faster drying.",
            "Apply copper-based or recommended fungicide if spreading.",
        ),
        "Rust": (
            "Rust-colored, orange, or reddish pustules on leaf surfaces.",
            "Remove infected leaves early and avoid wetting foliage late in the day.",
            "Consult local extension guidelines for rust-specific fungicides.",
        ),
    }
    for label in class_names:
        sym, org, chem = defaults.get(
            label,
            (
                "Inspect leaf spots, discoloration, wilting, or pest activity.",
                "Remove affected leaves and improve airflow and sanitation.",
                "Consult local agricultural extension guidelines before spraying.",
            ),
        )
        cur.execute(
            """
            INSERT OR IGNORE INTO remedies
            (disease_name, symptoms, organic_treatment, chemical_treatment, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (label, sym, org, chem, now),
        )
    conn.commit()
    conn.close()


init_db()


def verify_admin(x_admin_key: Optional[str] = Header(default=None)):
    if not x_admin_key or x_admin_key != ADMIN_KEY:
        raise HTTPException(status_code=401, detail="Invalid Admin Key")
    return True


def predict_with_model(image_bytes: bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if ai_model is not None:
        resized = img.resize((IMG_SIZE, IMG_SIZE))
        arr = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)
        probs = ai_model.predict(arr, verbose=0)[0]
        top_idx = int(np.argmax(probs))
        return class_names[top_idx], float(probs[top_idx])

    # Fallback demo prediction until your .keras model is placed in model/crop_disease_model.keras
    arr = np.asarray(img.resize((64, 64)), dtype=np.float32)
    score = float(np.mean(arr))
    idx = int(score) % len(class_names)
    conf = round(0.72 + ((score % 25) / 100.0), 4)
    return class_names[idx], min(conf, 0.99)


class RemedyIn(BaseModel):
    disease_name: str
    symptoms: str = ""
    organic_treatment: str = ""
    chemical_treatment: str = ""


SHARED_STYLES = """
    :root {
      --primary: #1b5e20;
      --primary-hover: #144317;
      --primary-light: #e8f5e9;
      --accent: #2e7d32;
      --text-dark: #1e293b;
      --text-muted: #64748b;
      --bg: #f4f8f4;
      --white: #ffffff;
      --border: #cbd5e1;
      --shadow-lg: 0 10px 25px rgba(27, 94, 32, 0.12);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', Roboto, sans-serif; }
    body {
      background: var(--bg);
      color: var(--text-dark);
      min-height: 100vh;
      padding: 24px 16px;
      display: flex;
      flex-direction: column;
      align-items: center;
    }
    .nav-pills {
      display: flex;
      gap: 10px;
      margin-bottom: 18px;
    }
    .nav-pill {
      text-decoration: none;
      padding: 8px 18px;
      border-radius: 999px;
      font-weight: 600;
      font-size: 0.9rem;
      background: var(--white);
      color: var(--primary);
      border: 1px solid rgba(27, 94, 32, 0.18);
    }
    .nav-pill.active {
      background: var(--primary);
      color: var(--white);
    }
"""

SCANNER_HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Agri Pest Detection</title>
  <style>
    {SHARED_STYLES}
    header {{ text-align: center; max-width: 720px; margin-bottom: 24px; }}
    h1 {{ font-size: 2.1rem; font-weight: 800; color: var(--primary); margin-bottom: 6px; }}
    .subtitle {{ color: var(--text-muted); font-size: 0.95rem; }}
    .main-card {{
      background: var(--white); width: 100%; max-width: 680px;
      border-radius: 20px; padding: 28px; box-shadow: var(--shadow-lg);
    }}
    .upload-zone {{
      border: 2px dashed #a3b899; background: #fafdfa; border-radius: 16px;
      padding: 36px 20px; text-align: center; cursor: pointer; transition: 0.2s;
    }}
    .upload-zone:hover, .upload-zone.dragover {{ border-color: var(--primary); background: var(--primary-light); }}
    .upload-icon {{ font-size: 40px; margin-bottom: 10px; }}
    .upload-text {{ font-weight: 600; font-size: 1.05rem; margin-bottom: 4px; }}
    .upload-subtext {{ font-size: 0.85rem; color: var(--text-muted); }}
    #fileInput {{ display: none; }}
    .preview-container {{
      display: none; margin-top: 16px; border-radius: 14px; overflow: hidden;
      border: 1px solid var(--border); background: #f8fafc; position: relative;
    }}
    #previewImage {{ width: 100%; max-height: 320px; object-fit: contain; display: block; }}
    .remove-btn {{
      position: absolute; top: 10px; right: 10px; width: 32px; height: 32px;
      border-radius: 50%; border: none; background: rgba(0,0,0,0.65); color: #fff;
      cursor: pointer; font-size: 15px;
    }}
    .btn-primary {{
      margin-top: 18px; width: 100%; background: var(--primary); color: #fff;
      border: none; border-radius: 12px; padding: 14px; font-size: 1rem;
      font-weight: 600; cursor: pointer;
    }}
    .btn-primary:disabled {{ background: #cbd5e1; color: #94a3b8; cursor: not-allowed; }}
    #statusMessage {{ margin-top: 12px; text-align: center; font-weight: 600; font-size: 0.9rem; display: none; }}
    .result-section {{ display: none; margin-top: 22px; border-top: 1px dashed var(--border); padding-top: 20px; }}
    .result-top {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 12px; }}
    .result-title {{ font-size: 1.35rem; font-weight: 800; }}
    .badge {{ background: var(--primary-light); color: var(--primary); padding: 6px 12px; border-radius: 10px; font-weight: 700; }}
    .meter {{ height: 8px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin-bottom: 18px; }}
    .meter-fill {{ height: 100%; background: var(--primary); width: 0%; transition: width 0.5s; }}
    .info-box {{ background: #f8fafc; border-left: 4px solid var(--primary); border-radius: 12px; padding: 14px; margin-bottom: 10px; }}
    .info-box.chem {{ background: #f0f9ff; border-left-color: #0284c7; }}
    .info-title {{ font-size: 0.8rem; font-weight: 700; text-transform: uppercase; margin-bottom: 4px; color: var(--primary); }}
    .info-box.chem .info-title {{ color: #0369a1; }}
  </style>
</head>
<body>
  <nav class="nav-pills">
    <a href="/" class="nav-pill active">Scanner</a>
    <a href="/admin" class="nav-pill">Admin</a>
  </nav>
  <header>
    <h1>Agri Pest Detection</h1>
    <p class="subtitle">Upload a leaf photo to detect crop diseases and view remedies</p>
  </header>
  <main class="main-card">
    <div class="upload-zone" id="dropZone">
      <div class="upload-icon">📸</div>
      <div class="upload-text">Click to choose or drag & drop a leaf photo</div>
      <div class="upload-subtext">JPG, PNG, WEBP</div>
      <input type="file" id="fileInput" accept="image/*" />
    </div>
    <div class="preview-container" id="previewContainer">
      <img id="previewImage" src="" alt="Preview" />
      <button class="remove-btn" id="removeBtn" type="button">✕</button>
    </div>
    <button class="btn-primary" id="detectBtn" disabled>Detect</button>
    <div id="statusMessage"></div>
    <div class="result-section" id="resultSection">
      <div class="result-top">
        <div class="result-title" id="diseaseName">—</div>
        <div class="badge" id="confidenceText">0%</div>
      </div>
      <div class="meter"><div class="meter-fill" id="confidenceBar"></div></div>
      <div class="info-box">
        <div class="info-title">Symptoms</div>
        <div id="symptomsText"></div>
      </div>
      <div class="info-box">
        <div class="info-title">Organic Remedy</div>
        <div id="organicText"></div>
      </div>
      <div class="info-box chem">
        <div class="info-title">Chemical Remedy</div>
        <div id="chemicalText"></div>
      </div>
    </div>
  </main>
  <script>
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("fileInput");
    const previewContainer = document.getElementById("previewContainer");
    const previewImage = document.getElementById("previewImage");
    const removeBtn = document.getElementById("removeBtn");
    const detectBtn = document.getElementById("detectBtn");
    const statusMessage = document.getElementById("statusMessage");
    const resultSection = document.getElementById("resultSection");
    let selectedFile = null;

    dropZone.addEventListener("click", () => fileInput.click());
    ["dragenter", "dragover"].forEach(ev => dropZone.addEventListener(ev, e => {{ e.preventDefault(); dropZone.classList.add("dragover"); }}));
    ["dragleave", "drop"].forEach(ev => dropZone.addEventListener(ev, e => {{ e.preventDefault(); dropZone.classList.remove("dragover"); }}));
    dropZone.addEventListener("drop", e => {{ if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]); }});
    fileInput.addEventListener("change", e => {{ if (e.target.files.length) setFile(e.target.files[0]); }});

    function setFile(file) {{
      selectedFile = file;
      previewImage.src = URL.createObjectURL(file);
      previewContainer.style.display = "block";
      dropZone.style.display = "none";
      detectBtn.disabled = false;
      resultSection.style.display = "none";
      statusMessage.style.display = "none";
    }}

    removeBtn.addEventListener("click", e => {{
      e.stopPropagation();
      selectedFile = null;
      fileInput.value = "";
      previewContainer.style.display = "none";
      dropZone.style.display = "block";
      detectBtn.disabled = true;
      resultSection.style.display = "none";
      statusMessage.style.display = "none";
    }});

    detectBtn.addEventListener("click", async () => {{
      if (!selectedFile) return;
      detectBtn.disabled = true;
      statusMessage.style.display = "block";
      statusMessage.style.color = "#2e7d32";
      statusMessage.textContent = "Detecting...";
      resultSection.style.display = "none";

      const fd = new FormData();
      fd.append("file", selectedFile, selectedFile.name);
      try {{
        const res = await fetch("/predict", {{ method: "POST", body: fd }});
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Detection failed");

        document.getElementById("diseaseName").textContent = data.disease;
        const pct = (data.confidence * 100).toFixed(1);
        document.getElementById("confidenceText").textContent = pct + "%";
        document.getElementById("confidenceBar").style.width = pct + "%";
        document.getElementById("symptomsText").textContent = data.remedy?.symptoms || "";
        document.getElementById("organicText").textContent = data.remedy?.organic_treatment || "";
        document.getElementById("chemicalText").textContent = data.remedy?.chemical_treatment || "";
        resultSection.style.display = "block";
        statusMessage.style.display = "none";
      }} catch (err) {{
        statusMessage.style.color = "#b91c1c";
        statusMessage.textContent = "Error: " + err.message;
      }} finally {{
        detectBtn.disabled = false;
      }}
    }});
  </script>
</body>
</html>
"""

ADMIN_HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Admin — Agri Pest Detection</title>
  <style>
    {SHARED_STYLES}
    .wrap {{ width: 100%; max-width: 900px; display: grid; gap: 20px; }}
    .card {{ background: var(--white); border-radius: 20px; padding: 24px; box-shadow: var(--shadow-lg); }}
    h1 {{ color: var(--primary); font-size: 1.8rem; margin-bottom: 14px; text-align: center; }}
    h2 {{ color: var(--primary); font-size: 1.1rem; margin-bottom: 12px; }}
    .row {{ display: flex; gap: 10px; flex-wrap: wrap; }}
    input, select, textarea {{
      width: 100%; padding: 11px 14px; border: 1px solid var(--border);
      border-radius: 12px; font-size: 0.95rem; margin-bottom: 12px;
    }}
    .row input {{ flex: 1; margin-bottom: 0; }}
    textarea {{ min-height: 70px; }}
    .btn {{
      background: var(--primary); color: #fff; border: none; border-radius: 12px;
      padding: 11px 20px; font-weight: 600; cursor: pointer;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: var(--primary-light); color: var(--primary); }}
  </style>
</head>
<body>
  <nav class="nav-pills">
    <a href="/" class="nav-pill">Scanner</a>
    <a href="/admin" class="nav-pill active">Admin</a>
  </nav>
  <h1>Admin Dashboard</h1>
  <div class="wrap">
    <div class="card">
      <h2>Unlock (Key: admin123)</h2>
      <div class="row">
        <input type="password" id="keyInput" placeholder="Enter admin key (admin123)" />
        <button class="btn" id="loadBtn" type="button">Load</button>
      </div>
      <div id="msg" style="margin-top: 10px; font-weight: 600;"></div>
    </div>
    <div class="card">
      <h2>Edit Remedy</h2>
      <select id="diseaseSelect"></select>
      <textarea id="symptoms" placeholder="Symptoms"></textarea>
      <textarea id="organic" placeholder="Organic treatment"></textarea>
      <textarea id="chemical" placeholder="Chemical treatment"></textarea>
      <button class="btn" id="saveBtn" type="button">Save Remedy</button>
    </div>
    <div class="card">
      <h2>Recent Scans</h2>
      <table>
        <thead><tr><th>ID</th><th>File</th><th>Disease</th><th>Confidence</th><th>Time</th></tr></thead>
        <tbody id="scansBody"><tr><td colspan="5">Click Load above.</td></tr></tbody>
      </table>
    </div>
  </div>
  <script>
    const keyInput = document.getElementById("keyInput");
    const msg = document.getElementById("msg");
    const diseaseSelect = document.getElementById("diseaseSelect");
    const symptoms = document.getElementById("symptoms");
    const organic = document.getElementById("organic");
    const chemical = document.getElementById("chemical");
    let map = {{}};

    function headers() {{
      return {{ "Content-Type": "application/json", "X-Admin-Key": keyInput.value.trim() }};
    }}
    function fill() {{
      const r = map[diseaseSelect.value] || {{}};
      symptoms.value = r.symptoms || "";
      organic.value = r.organic_treatment || "";
      chemical.value = r.chemical_treatment || "";
    }}
    document.getElementById("loadBtn").addEventListener("click", async () => {{
      try {{
        const [r1, r2] = await Promise.all([
          fetch("/admin/remedies", {{ headers: headers() }}),
          fetch("/admin/scans", {{ headers: headers() }})
        ]);
        if (!r1.ok || !r2.ok) throw new Error("Check admin key (default: admin123)");
        const rems = await r1.json();
        const scans = await r2.json();
        map = {{}};
        diseaseSelect.innerHTML = "";
        rems.forEach(x => {{
          map[x.disease_name] = x;
          const o = document.createElement("option");
          o.value = x.disease_name;
          o.textContent = x.disease_name;
          diseaseSelect.appendChild(o);
        }});
        fill();
        document.getElementById("scansBody").innerHTML = scans.length
          ? scans.map(s => `<tr><td>${{s.id}}</td><td>${{s.filename}}</td><td>${{s.predicted_disease}}</td><td>${{(s.confidence*100).toFixed(1)}}%</td><td>${{s.created_at}}</td></tr>`).join("")
          : `<tr><td colspan="5">No scans yet.</td></tr>`;
        msg.style.color = "#1b5e20";
        msg.textContent = "Loaded.";
      }} catch (e) {{
        msg.style.color = "#b91c1c";
        msg.textContent = e.message;
      }}
    }});
    diseaseSelect.addEventListener("change", fill);
    document.getElementById("saveBtn").addEventListener("click", async () => {{
      const payload = {{
        disease_name: diseaseSelect.value,
        symptoms: symptoms.value,
        organic_treatment: organic.value,
        chemical_treatment: chemical.value
      }};
      const res = await fetch("/admin/remedies", {{ method: "POST", headers: headers(), body: JSON.stringify(payload) }});
      if (res.ok) {{
        map[payload.disease_name] = payload;
        msg.style.color = "#1b5e20";
        msg.textContent = "Saved!";
      }} else {{
        msg.style.color = "#b91c1c";
        msg.textContent = "Could not save (check admin key).";
      }}
    }});
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home_page():
    return SCANNER_HTML


@app.get("/admin", response_class=HTMLResponse)
def admin_page():
    return ADMIN_HTML


@app.post("/predict")
async def predict_disease(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image.")
    data = await file.read()
    disease, confidence = predict_with_model(data)

    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO scan_logs (filename, predicted_disease, confidence, created_at) VALUES (?, ?, ?, ?)",
        (file.filename or "leaf.jpg", disease, confidence, datetime.utcnow().isoformat()),
    )
    row = cur.execute("SELECT * FROM remedies WHERE disease_name = ?", (disease,)).fetchone()
    conn.commit()
    conn.close()

    return {
        "disease": disease,
        "confidence": round(confidence, 4),
        "remedy": dict(row) if row else None,
    }


@app.get("/admin/remedies", dependencies=[Depends(verify_admin)])
def list_remedies():
    conn = get_db()
    rows = conn.execute("SELECT * FROM remedies ORDER BY disease_name ASC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.post("/admin/remedies", dependencies=[Depends(verify_admin)])
def upsert_remedy(item: RemedyIn):
    now = datetime.utcnow().isoformat()
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO remedies (disease_name, symptoms, organic_treatment, chemical_treatment, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(disease_name) DO UPDATE SET
            symptoms = excluded.symptoms,
            organic_treatment = excluded.organic_treatment,
            chemical_treatment = excluded.chemical_treatment,
            updated_at = excluded.updated_at
        """,
        (item.disease_name, item.symptoms, item.organic_treatment, item.chemical_treatment, now),
    )
    conn.commit()
    conn.close()
    return {"status": "saved"}


@app.get("/admin/scans", dependencies=[Depends(verify_admin)])
def list_scans(limit: int = 50):
    conn = get_db()
    rows = conn.execute("SELECT * FROM scan_logs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)