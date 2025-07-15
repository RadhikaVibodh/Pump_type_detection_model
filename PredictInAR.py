import requests
import base64
import os
import uuid
from PIL import Image
import numpy as np
import tensorflow as tf
import urllib3
import matplotlib.pyplot as plt

from src.inference import predict_image

# --- Disable insecure request warning ---
#urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# --- ThingWorx configuration ---
THINGWORX_URL = "https://arvrdev.kbl.co.in:8443/Thingworx"
APP_KEY = "d15485f6-b150-4af2-86ad-d862c233e509"
THING_NAME = "Python_data"
PROPERTY_NAME = "capture_image"

# --- Prepare request ---
url = f"{THINGWORX_URL}/Things/{THING_NAME}/Properties/{PROPERTY_NAME}"
headers = {
    "Accept": "application/json",
    "appKey": APP_KEY
}

# --- Model path & labels ---
MODEL_PATH = "models/pump_classifier.keras"
CLASS_NAMES = ['SplitCase', 'EndSuction', 'VerticalTurbine']

# --- Decode base64 image and save to file ---
image_path = None
try:
    response = requests.get(url, headers=headers, verify=False)
    response.raise_for_status()
    data = response.json()

    base64_data = data["rows"][0][PROPERTY_NAME]
    if base64_data.startswith("data:image"):
        base64_data = base64_data.split(",")[1]

    # Save image to file
    image_path = "capture_output.png"
    with open(image_path, "wb") as f:
        f.write(base64.b64decode(base64_data))
    print(f"✅ Image saved as {image_path}")

except Exception as e:
    print(f"❌ Failed to retrieve or decode image: {e}")

# --- Run prediction ---
def update_thingworx_property(thingworx_url, app_key, thing_name, property_name, value):
    url = f"{thingworx_url}/Things/{thing_name}/Properties/{property_name}"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "appKey": app_key
    }

    payload = {property_name: value}

    try:
        response = requests.put(url, headers=headers, json=payload, verify=False)
        response.raise_for_status()
        print(f"✅ ThingWorx property '{property_name}' updated to: {value}")
    except requests.exceptions.RequestException as e:
        print(f"❌ Failed to update ThingWorx property '{property_name}': {e}")


if image_path and os.path.exists(image_path):
    predicted_class, confidence = predict_image(image_path, MODEL_PATH, CLASS_NAMES)

    if predicted_class:
        combined_result = f"{predicted_class} ({confidence:.2f})"
        update_thingworx_property(
            thingworx_url=THINGWORX_URL,
            app_key=APP_KEY,
            thing_name=THING_NAME,
            property_name="Pump_Type",  # Your target ThingWorx property
            value=combined_result
        )
else:
    print(f"❌ Image not found or failed to decode: {image_path}")


