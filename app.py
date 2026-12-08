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
        " remove crop debris after harvest.\n• Apply
