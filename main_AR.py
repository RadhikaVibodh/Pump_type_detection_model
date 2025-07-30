import os
import requests
import base64
import urllib3
import cv2 as cv
import numpy as np
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# --- ThingWorx Configuration ---
THINGWORX_URL = "https://arvrdev.kbl.co.in:8443/Thingworx"
APP_KEY = "d15485f6-b150-4af2-86ad-d862c233e509"
THING_NAME = "Python_data"
CAPTURE_PROPERTY = "capture_image"
PREDICTION_PROPERTY = "Pump_Type"
#PREDICTION_PERCENTAGE = "prediction_per"

MODEL_PATH = "models/pump_classifier.keras"
CLASS_NAMES = ['EndSuction', 'VerticalTurbine', 'SplitCase']

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def fetch_image_from_thingworx():
    url = f"{THINGWORX_URL}/Things/{THING_NAME}/Properties/{CAPTURE_PROPERTY}"
    headers = {
        "Accept": "application/json",
        "appKey": APP_KEY
    }

    try:
        response = requests.get(url, headers=headers, verify=False)
        response.raise_for_status()
        base64_data = response.json()["rows"][0][CAPTURE_PROPERTY]

        if base64_data.startswith("data:image"):
            base64_data = base64_data.split(",")[1]

        image_path = "captured_image.png"
        with open(image_path, "wb") as f:
            f.write(base64.b64decode(base64_data))
        print(f"✅ Image saved as: {image_path}")
        return image_path

    except Exception as e:
        print(f"❌ Error fetching or decoding image: {e}")
        return None

def predict_image(image_path, model_path, class_names):
    print(f"🖼️ Reading image from: {image_path}")

    if not os.path.exists(image_path):
        print(f"❌ Image file not found: {image_path}")
        return None

    try:
        model = load_model(model_path)
        print("✅ Model loaded.")
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return None

    img = cv.imread(image_path)
    if img is None:
        print(f"❌ Failed to read image: {image_path}")
        return None

    try:
        img = cv.resize(img, (128, 128), interpolation=cv.INTER_AREA)
        img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        img_norm = np.expand_dims(img_rgb / 255.0, axis=0)

        print("🧠 Predicting...")
        prediction = model.predict(img_norm, verbose=0)

        print(f"🔢 Raw prediction: {prediction}")
        index = int(np.argmax(prediction))
        confidence = float(prediction[0][index])
        predicted_class = class_names[index]

        print(f"✅ Predicted class: {predicted_class} with confidence: {confidence:.2f}")
        return predicted_class, confidence

    except Exception as e:
        print(f"❌ Error during preprocessing or prediction: {e}")
        return None

def update_thingworx_property(value):
    url = f"{THINGWORX_URL}/Things/{THING_NAME}/Properties/{PREDICTION_PROPERTY}"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "appKey": APP_KEY
    }

    payload = {PREDICTION_PROPERTY: value}

    try:
        print(f"📤 Sending payload: {payload} to {url}")
        response = requests.put(url, headers=headers, json=payload, verify=False)
        print(f"📨 Response: {response.text}")

        response.raise_for_status()
        print(f"✅ Updated ThingWorx property: {PREDICTION_PROPERTY} → {value}")
    except Exception as e:
        print(f"❌ Failed to update ThingWorx property: {e}")

# --- Main Execution ---
if __name__ == "__main__":
    image_path = fetch_image_from_thingworx()

    if image_path and os.path.exists(image_path):
        result = predict_image(image_path, MODEL_PATH, CLASS_NAMES)
        if result is not None:
            predicted_class, confidence = result
            result_text = f"{predicted_class} ({confidence:.2f})"
            print(f"🚀 Sending to ThingWorx: {result_text}")
            #update_thingworx_property(predicted_class)
            update_thingworx_property(result_text)
            print(f"✅ Final Output: {result_text}")
            img = cv.imread(image_path)
            plt.imshow(img)
            plt.title(f'Prediction: {predicted_class} ({confidence:.2f})')
            plt.axis('off')
            plt.show()
        else:
            print("❌ Prediction failed or returned None.")
    else:
        print("❌ Image not available.")
