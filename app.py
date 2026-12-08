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

ADMIN_USERNAME = "abhinav"
ADMIN_PASSWORD = "abhinav200628"
CONFIDENCE_THRESHOLD = 0.60

IMG_SIZE = (224, 224)

model = None
class_names: list[str] = []

DEFAULT_REMEDIES: dict[str, str] = {
    "Apple___Apple_scab": (
        "• Prune and remove fallen infected leaves and twigs in autumn/winter to"
        " reduce overwintering spores.\n• Improve canopy airflow through"
        " pruning and avoid overhead wetting of foliage.\n• Apply protective"
        " fungicides (such as captan, mancozeb, or sulfur/lime-sulfur where"
        " approved) starting at green-tip/pink bud during wet periods."
    ),
    "Apple___Black_rot": (
        "• Remove and destroy mummified fruit, dead wood, and cankered branches"
        " well away from the orchard.\n• Prune out diseased limbs at least 15–20"
        " cm below visible symptoms and sanitize tools between cuts.\n• Apply"
        " protectant fungicides (captan, mancozeb, or ziram) from pink/bloom"
        " through cover sprays and manage borer/wound injuries."
    ),
    "Apple___Cedar_apple_rust": (
        "• Remove nearby eastern red cedar / juniper galls where feasible, as"
        " the fungus alternates between both hosts.\n• Plant rust-resistant"
        " apple varieties when establishing new trees.\n• Apply targeted"
        " fungicides (such as myclobutanil, mancozeb, or propiconazole) from"
        " pink bud through petal fall."
    ),
    "Apple___healthy": (
        "• Leaf appears healthy. Maintain balanced nutrition, proper"
        " spacing/pruning for airflow, and regular orchard scouting."
    ),
    "Background_without_leaves": (
        "• No crop leaf detected in the frame. Retake a close, well-lit photo"
        " focused directly on a single leaf."
    ),
    "Blueberry___healthy": (
        "• Leaf appears healthy. Maintain acidic soil pH (around 4.5–5.5),"
        " consistent moisture without waterlogging, and organic mulch."
    ),
    "Cherry___healthy": (
        "• Leaf appears healthy. Continue routine pruning for sunlight"
        " penetration, balanced fertilization, and pest monitoring."
    ),
    "Cherry___Powdery_mildew": (
        "• Prune overcrowded shoots to increase air circulation and sunlight"
        " inside the canopy.\n• Avoid excessive late-season nitrogen that"
        " promotes succulent susceptible shoots.\n• Apply sulfur, potassium"
        " bicarbonate, or registered powdery mildew fungicides at early symptom"
        " onset."
    ),
    "Corn___Cercospora_leaf_spot Gray_leaf_spot": (
        "• Rotate corn with non-host crops (such as soybean or small grains) and"
        " manage heavy surface residue where practical.\n• Choose hybrids with"
        " strong Gray Leaf Spot tolerance for high-humidity fields.\n• Apply"
        " foliar strobilurin, triazole, or mixed-mode fungicides around"
        " tasseling/silking if lesion pressure rises."
    ),
    "Corn___Common_rust": (
        "• Select resistant or moderately resistant corn hybrids for future"
        " plantings.\n• Monitor fields during cool, moist nights and moderate"
        " daytime temperatures.\n• Foliar fungicides are typically only needed on"
        " susceptible seed/sweet corn or severe early infection before silking."
    ),
    "Corn___healthy": (
        "• Leaf appears healthy. Maintain balanced NPK fertility, adequate soil"
        " moisture, and regular field scouting."
    ),
    "Corn___Northern_Leaf_Blight": (
        "• Use resistant hybrids carrying Ht genes or strong partial"
        " resistance.\n• Practice crop rotation and residue management in fields"
        " with recurring blight.\n• Apply effective foliar fungicides starting"
        " around silking if lesions reach upper leaves under humid conditions."
    ),
    "Grape___Black_rot": (
        "• Remove and burn or bury mummified berries, infected tendrils, and"
        " canes during dormant pruning.\n• Keep vines trellised and leaf-pulled"
        " for rapid drying after rain or dew.\n• Apply fungicides (such as"
        " mancozeb, captan, myclobutanil, or ziram) from early shoot growth"
        " through fruit set/veraison."
    ),
    "Grape___Esca_(Black_Measles)": (
        "• Avoid pruning during wet weather and protect large pruning wounds"
        " with pruning paste or wound sealant.\n• Mark and remove severely"
        " declining vines; avoid taking cuttings from symptomatic mother"
        " vines.\n• There is no curative spray once wood is colonized—focus on"
        " sanitation, stress reduction, and trunk renewal."
    ),
    "Grape___healthy": (
        "• Leaf appears healthy. Maintain canopy management, balanced"
        " irrigation, and regular vineyard monitoring."
    ),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": (
        "• Prune and remove fallen infected leaves and manage vineyard weeds to"
        " lower humidity.\n• Train vines properly to improve air movement and"
        " sunlight exposure.\n• Apply broad-spectrum protectant fungicides (such"
        " as mancozeb or captan) during humid periods if needed."
    ),
    "Orange___Haunglongbing_(Citrus_greening)": (
        "• Vector-borne bacterial disease (Huanglongbing / HLB) spread by Asian"
        " citrus psyllid—promptly remove and destroy confirmed infected trees"
        " where recommended locally to limit spread.\n• Control citrus psyllids"
        " using integrated pest management (beneficial insects, horticultural"
        " oils, or approved insecticides).\n• Use only certified disease-free"
        " nursery stock and maintain tree vigor with balanced nutrition and"
        " irrigation."
    ),
    "Peach___Bacterial_spot": (
        "• Plant resistant peach cultivars and avoid planting in sandy, windy"
        " sites with high disease pressure.\n• Prune out damaged twigs and"
        " maintain balanced tree nutrition without over-fertilizing.\n• Apply"
        " copper bactericides carefully (observing leaf-drop/phytotoxicity"
        " limits) or oxytetracycline where approved during wet periods."
    ),
    "Peach___healthy": (
        "• Leaf appears healthy. Keep up regular orchard sanitation, pruning,"
        " and balanced soil care."
    ),
    "Pepper,_bell___Bacterial_spot": (
        "• Use certified pathogen-free seed and transplants; avoid working in"
        " wet pepper fields.\n• Rotate with non-host crops for 2–3 years and"
        " remove crop debris after harvest.\n• Apply fixed copper sprays (often"
        " tank-mixed with mancozeb where permitted) early, noting"
        " copper-tolerant strains may occur."
    ),
    "Pepper,_bell___healthy": (
        "• Leaf appears healthy. Maintain consistent watering, balanced"
        " calcium/nitrogen nutrition, and routine pest checks."
    ),
    "Potato___Early_blight": (
        "• Rotate potatoes with non-solanaceous crops for 2–3 years and"
        " eliminate volunteer potatoes and nightshade weeds.\n• Hill rows"
        " properly, avoid water stress, and irrigate at the base rather than"
        " overhead when possible.\n• Apply protectant or targeted fungicides"
        " (such as chlorothalonil, mancozeb, azoxystrobin, or difenoconazole)"
        " starting when lesions appear."
    ),
    "Potato___healthy": (
        "• Leaf appears healthy. Maintain steady soil moisture, proper hilling,"
        " and regular crop scouting."
    ),
    "Potato___Late_blight": (
        "• Destroy cull piles, volunteer tubers, and infected foliage"
        " immediately—late blight spreads rapidly in cool, wet weather.\n•"
        " Avoid prolonged leaf wetness and ensure good soil drainage and"
        " hilling to protect tubers.\n• Apply late-blight-effective fungicides"
        " (such as mandipropamid, fluopicolide, cyazofamid, or"
        " mancozeb/chlorothalonil per local label) promptly."
    ),
    "Raspberry___healthy": (
        "• Leaf appears healthy. Prune spent floricanes after harvest, keep"
        " rows narrow for airflow, and maintain even moisture."
    ),
    "Soybean___healthy": (
        "• Leaf appears healthy. Continue routine field scouting for foliar"
        " diseases, pod/leaf feeders, and weed competition."
    ),
    "Squash___Powdery_mildew": (
        "• Space plants for good airflow and sunlight penetration; remove"
        " heavily infected older leaves.\n• Avoid excess nitrogen fertilizer and"
        " water at the soil level.\n• Apply sulfur, potassium bicarbonate,"
        " horticultural oil, or approved powdery mildew fungicides early (avoid"
        " sulfur in high heat)."
    ),
    "Strawberry___healthy": (
        "• Leaf appears healthy. Maintain clean straw/mulch bedding, balanced"
        " feeding, and runner/crown health."
    ),
    "Strawberry___Leaf_scorch": (
        "• Remove infected leaves after harvest (renovation) and use"
        " disease-free transplants.\n• Avoid overhead irrigation and crowding"
        " so foliage dries quickly.\n• Apply captan or other registered"
        " fungicides during wet periods if scorch is recurring."
    ),
    "Tomato___Bacterial_spot": (
        "• Use pathogen-free seed and transplants; sanitize trays, stakes, and"
        " tools, and avoid handling wet plants.\n• Rotate out of tomatoes and"
        " peppers for at least 2–3 years and remove infected plant debris.\n•"
        " Apply copper-based bactericides (frequently combined with mancozeb"
        " where permitted) early in the season."
    ),
    "Tomato___Early_blight": (
        "• Stake or cage plants, mulch soil to prevent rain splash, and remove"
        " lower infected leaves.\n• Water at the base in the morning rather than"
        " wetting foliage.\n• Apply fungicides (such as mancozeb, chlorothalonil,"
        " or copper/strobilurin products) at first sign of target-like spots."
    ),
    "Tomato___healthy": (
        "• Leaf appears healthy. Keep soil evenly moist, prune suckers/lower"
        " leaves for airflow, and monitor regularly."
    ),
    "Tomato___Late_blight": (
        "• Uproot and bag/destroy severely infected plants immediately to stop"
        " spore spread in cool, damp weather.\n• Avoid overhead watering and"
        " improve airflow around foliage.\n• Apply late-blight fungicides (such"
        " as mandipropamid, famoxadone/cymoxanil, or chlorothalonil/mancozeb per"
        " label) right away."
    ),
    "Tomato___Leaf_Mold": (
        "• Lower relative humidity and increase ventilation (especially in"
        " greenhouses/tunnels) and space plants wider.\n• Avoid overhead"
        " watering and prune lower leaves to improve air movement.\n• Apply"
        " registered fungicides (such as mancozeb, chlorothalonil, or"
        " difenoconazole) if infection persists."
    ),
    "Tomato___Septoria_leaf_spot": (
        "• Prune off lower leaves showing small circular spots with dark"
        " borders and apply mulch over bare soil.\n• Rotate crops and clear"
        " infected tomato/weed debris after harvest.\n• Apply protectant"
        " fungicides (such as chlorothalonil, mancozeb, or copper) every 7–10"
        " days during wet weather."
    ),
    "Tomato___Spider_mites Two-spotted_spider_mite": (
        "• Rinse undersides of leaves with a strong jet of water to knock down"
        " mites and reduce dusty conditions.\n• Remove heavily infested leaves"
        " and conserve predatory mites/lady beetles; avoid broad-spectrum"
        " insecticides that flare mites.\n• Apply insecticidal soap,"
        " horticultural/neem oil, or an approved miticide thoroughly to leaf"
        " undersides."
    ),
    "Tomato___Target_Spot": (
        "• Improve airflow via pruning and staking, mulch soil to reduce"
        " splash, and remove heavily spotted leaves.\n• Rotate crops and clean up"
        " infected residue after harvest.\n• Apply effective fungicides (such as"
        " mancozeb, chlorothalonil, or azoxystrobin/difenoconazole) when spots"
        " appear."
    ),
    "Tomato___Tomato_mosaic_virus": (
        "• Rogue out and destroy infected plants—there is no chemical cure for"
        " plant viruses.\n• Wash hands with soap/milk before handling plants,"
        " sanitize tools, and avoid tobacco products near tomato handling.\n•"
        " Use virus-free seed/transplants and resistant varieties where"
        " available."
    ),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": (
        "• Remove and destroy infected plants to reduce virus reservoirs and"
        " manage silverleaf whiteflies (Bemisia tabaci).\n• Use"
        " insect-exclusion netting in nurseries/tunnels, reflective mulches,"
        " and yellow sticky traps to monitor whiteflies.\n• Plant"
        " TYLCV-resistant tomato varieties and apply approved whitefly controls"
        " as needed."
    ),
}


def format_label(raw_label: str) -> str:
  cleaned = raw_label.replace("___", " — ").replace("_", " ")
  return " ".join(cleaned.split())


def verify_admin(username: Optional[str], password: Optional[str]) -> None:
  if (username or "").strip() != ADMIN_USERNAME or (
      password or ""
  ) != ADMIN_PASSWORD:
    raise HTTPException(
        status_code=401, detail="Invalid Admin Username or Password."
    )


def init_db() -> None:
  conn = sqlite3.connect(DB_PATH)
  cur = conn.cursor()
  cur.execute("""
        CREATE TABLE IF NOT EXISTS remedies (
            disease_name TEXT PRIMARY KEY,
            remedy_text TEXT NOT NULL
        )
        """)
  for disease_name, remedy_text in DEFAULT_REMEDIES.items():
    cur.execute(
        """
            INSERT OR IGNORE INTO remedies (disease_name, remedy_text)
            VALUES (?, ?)
            """,
        (disease_name, remedy_text),
    )
  conn.commit()
  conn.close()


def get_remedy(raw_label: str) -> str:
  conn = sqlite3.connect(DB_PATH)
  cur = conn.cursor()
  cur.execute(
      "SELECT remedy_text FROM remedies WHERE disease_name = ?", (raw_label,)
  )
  row = cur.fetchone()
  if row and row[0].strip():
    conn.close()
    return row[0]

  cur.execute("SELECT disease_name, remedy_text FROM remedies")
  all_rows = cur.fetchall()
  conn.close()

  normalized_target = format_label(raw_label).lower()
  for name, text in all_rows:
    if format_label(name).lower() == normalized_target and text.strip():
      return text

  if raw_label in DEFAULT_REMEDIES:
    return DEFAULT_REMEDIES[raw_label]

  return (
      "No specific remedy entry found for this class. Verify the crop and"
      " consult local agricultural extension guidance."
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
            "raw_label": (
                class_names[int(i)]
                if int(i) < len(class_names)
                else f"Class {int(i)}"
            ),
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
    raw_label = best["raw_label"]
    label = best["label"]
    confidence = best["confidence"]
    remedy = get_remedy(raw_label)

    is_background = "background" in raw_label.lower()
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
    })
  except Exception as exc:
    raise HTTPException(
        status_code=500, detail=f"Prediction failed: {exc}"
    ) from exc


@app.post("/api/remedy")
async def update_remedy(
    admin_username: str = Form(...),
    admin_password: str = Form(...),
    disease_name: str = Form(...),
    remedy_text: str = Form(...),
) -> JSONResponse:
  verify_admin(admin_username, admin_password)
  if not disease_name.strip() or not remedy_text.strip():
    raise HTTPException(
        status_code=400,
        detail="Please enter both condition name and remedy details.",
    )

  save_remedy(disease_name, remedy_text)
  return JSONResponse({"status": "saved", "disease_name": disease_name.strip()})


@app.get("/api/remedies")
async def list_remedies(
    admin_username: Optional[str] = None,
    admin_password: Optional[str] = None,
) -> JSONResponse:
  verify_admin(admin_username, admin_password)
  conn = sqlite3.connect(DB_PATH)
  cur = conn.cursor()
  cur.execute(
      "SELECT disease_name, remedy_text FROM remedies ORDER BY disease_name ASC"
  )
  rows = [
      {
          "disease_name": r[0],
          "display_name": format_label(r[0]),
          "remedy_text": r[1],
      }
      for r in cur.fetchall()
  ]
  conn.close()
  available_classes = class_names if class_names else list(DEFAULT_REMEDIES.keys())
  return JSONResponse({"remedies": rows, "classes": available_classes})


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
      max-width: 740px;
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

    .tabs {
      display: flex;
      gap: 10px;
      margin: 16px 0;
    }

    .tab-btn {
      flex: 1;
      padding: 12px 14px;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: var(--card-bg);
      color: var(--forest);
      font-weight: 700;
      font-size: 0.96rem;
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
      border-radius: 20px;
      padding: 18px;
      box-shadow: 0 10px 26px rgba(36, 82, 58, 0.06);
    }

    .panel.active {
      display: block;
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

    input[type="file"],
    input[type="password"],
    input[type="text"],
    select,
    textarea {
      width: 100%;
      max-width: 100%;
      padding: 10px 12px;
      border-radius: 12px;
      border: 1px solid #c5d6c9;
      font-size: 0.94rem;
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
      padding: 13px 18px;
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
      padding: 11px 16px;
      border-radius: 12px;
      font-weight: 700;
      cursor: pointer;
      width: 100%;
      margin-bottom: 16px;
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

    .remedy-box {
      margin-top: 12px;
      padding: 14px;
      border-radius: 12px;
      background: var(--petal-soft);
      border: 1px solid var(--petal-border);
      font-size: 0.92rem;
      line-height: 1.45;
      white-space: pre-line;
      overflow-wrap: break-word;
      word-break: break-word;
    }

    .remedy-item {
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 12px 14px;
      margin-bottom: 10px;
      background: #fbfdfb;
      overflow-wrap: break-word;
      word-break: break-word;
    }

    .status-msg {
      margin-top: 10px;
      font-weight: 600;
      font-size: 0.92rem;
    }

    .admin-footer-wrap {
      display: flex;
      justify-content: flex-end;
      margin-top: 24px;
    }

    .admin-footer {
      padding: 12px 16px;
      border-radius: 14px;
      background: var(--sage-soft);
      border: 1px solid var(--border);
      text-align: right;
      color: var(--forest);
      font-weight: 700;
      font-size: 0.88rem;
      line-height: 1.45;
      max-width: 100%;
    }
  </style>
</head>
<body>
  <div class="container">
    <header class="hero">
      <div class="badge">🌿 Botanical Crop Care</div>
      <h1>Agriculture Pest Detection</h1>
      <p class="subtitle">Upload a crop leaf photo in the Scanner to identify its condition and view targeted remedies.</p>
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
        <h2 id="predLabel"></h2>
        <div style="color:var(--muted); font-size:0.92rem;" id="predConf"></div>
        <div class="warning-box" id="predWarning"></div>
        <div class="top3-box">
          <strong>Top 3 Matches:</strong>
          <ul id="top3List"></ul>
        </div>
        <div class="remedy-box">
          <strong>🌼 Specific Remedy & Care:</strong>
          <div id="predRemedy" style="margin-top:6px;"></div>
        </div>
      </div>
      <div class="status-msg" id="scanStatus"></div>
    </section>

    <section class="panel" id="panel-admin">
      <h2 style="margin:0 0 8px; color:var(--forest);">Admin Remedy Manager</h2>
      <p style="margin:0 0 14px; color:var(--muted); font-size:0.92rem;">
        Sign in with your Admin credentials to view, add, or update crop disease remedies.
      </p>

      <label for="adminUser"><strong>Admin Username</strong></label>
      <input type="text" id="adminUser" placeholder="Enter Admin Username" autocomplete="username" />

      <label for="adminPass"><strong>Admin Password</strong></label>
      <input type="password" id="adminPass" placeholder="Enter Admin Password" autocomplete="current-password" />

      <button type="button" class="btn-secondary" onclick="loadRemedies()">Login & Load Saved Remedies</button>

      <form onsubmit="saveRemedyForm(event)">
        <label for="diseaseName"><strong>Condition / Class Name</strong></label>
        <input type="text" id="diseaseName" list="classSuggestions" placeholder="e.g., Potato___Early_blight" required />
        <datalist id="classSuggestions"></datalist>

        <label for="remedyText"><strong>Remedy & Care Instructions</strong></label>
        <textarea id="remedyText" placeholder="Enter recommended treatment, spray, or cultural care..." required></textarea>

        <button type="submit" class="btn-primary">Save / Update Remedy</button>
      </form>

      <div class="status-msg" id="adminStatus"></div>
      <div id="remediesList" style="margin-top:16px;"></div>

      <div class="admin-footer-wrap">
        <footer class="admin-footer">
          ABHINAV SHARMA<br />
          NH-2024-07-BIV<br />
          3RD YEAR HORTICULTURE<br />
          COHF, NERI
        </footer>
      </div>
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
      const user = document.getElementById("adminUser").value;
      const pass = document.getElementById("adminPass").value;
      const status = document.getElementById("adminStatus");
      const listEl = document.getElementById("remediesList");
      const dl = document.getElementById("classSuggestions");

      status.style.color = "var(--forest)";
      status.textContent = "Verifying and loading...";

      try {
        const url = "/api/remedies?admin_username=" + encodeURIComponent(user) +
                    "&admin_password=" + encodeURIComponent(pass);
        const res = await fetch(url);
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
            div.innerHTML = `<strong>${escapeHtml(item.display_name)}</strong> <span style="color:var(--muted); font-size:0.82rem;">(${escapeHtml(item.disease_name)})</span><div style="margin-top:6px;white-space:pre-line;font-size:0.9rem;">${escapeHtml(item.remedy_text)}</div>`;
            listEl.appendChild(div);
          });
        }
        status.textContent = `Logged in as ${user}. Loaded ${data.remedies.length} remedies.`;
      } catch (err) {
        listEl.innerHTML = "";
        status.style.color = "#9e2a2b";
        status.textContent = err.message;
      }
    }

    async function saveRemedyForm(event) {
      event.preventDefault();
      const user = document.getElementById("adminUser").value;
      const pass = document.getElementById("adminPass").value;
      const name = document.getElementById("diseaseName").value;
      const text = document.getElementById("remedyText").value;
      const status = document.getElementById("adminStatus");

      const formData = new FormData();
      formData.append("admin_username", user);
      formData.append("admin_password", pass);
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
