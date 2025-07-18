import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

def predict_image(image_path, model_path, class_names):
    model = load_model(model_path)

    img = cv.imread(image_path)
    img = cv.resize(img, (128, 128))
    img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    img_norm = np.array([img_rgb]) / 255.0

    prediction = model.predict(img_norm)
    index = np.argmax(prediction)
    confidence = prediction[0][index]

    plt.imshow(img_rgb)
    plt.title(f'Prediction: {class_names[index]} ({confidence:.2f})')
    plt.axis('off')
    plt.show()
