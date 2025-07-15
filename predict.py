import cv2 as cv
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from src.inference import predict_image
from src.data_loader import load_image

# Configurations
MODEL_PATH = "models/pump_classifier.keras"
TEST_IMAGE = r"G:\working2023\AI study\pump_api_project\test.jpg" #path to test image
CLASS_NAMES = ['SplitCase', 'EndSuction', 'VerticalTurbine']


def predict_image(model_path, image_path, class_names):
    model = tf.keras.models.load_model(model_path)
    image = load_image(image_path)  # Reuse the same preprocessing

    if image is None:
        raise ValueError("Failed to load image for prediction.")

    prediction = model.predict(np.array([image]))
    index = np.argmax(prediction)

    print(f"Prediction: {class_names[index]}")

    # Show the image
    plt.imshow(image.squeeze(), cmap='gray')
    plt.title(f"Predicted: {class_names[index]}")
    plt.axis('off')
    plt.show()

    return class_names[index]

def main():
    print("Running inference...")
    try:
        predict_image(MODEL_PATH, TEST_IMAGE, CLASS_NAMES)
    except Exception as e:
        print(f"❌ Error: {e}")

#def main():
 #   print("Running inference...")
 #  predict_image(MODEL_PATH, TEST_IMAGE, CLASS_NAMES)

if __name__ == "__main__":
    main()
