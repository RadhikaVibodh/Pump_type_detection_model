from PIL import Image
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import os

def predict_image(image_path, model_path, class_names):
    if not os.path.exists(image_path) or os.path.getsize(image_path) == 0:
        print(f"❌ File not found or empty: {image_path}")
        return None

    try:
        model = tf.keras.models.load_model(model_path)
        img = Image.open(image_path).convert("L")
        img_resized = img.resize((128, 128))
        img_array = np.array(img_resized).astype(np.float32) / 255.0

        input_tensor = np.expand_dims(img_array, axis=(0, -1))

        prediction = model.predict(input_tensor)
        class_index = np.argmax(prediction)
        confidence = prediction[0][class_index]

        # Show image with title
        plt.imshow(img_resized, cmap='gray')
        plt.axis('off')
        plt.title(f"Predicted: {class_names[class_index]} ({confidence:.2f})")
        plt.show()

        print(f"✅ Predicted class: {class_names[class_index]} ({confidence:.2f})")
        return class_names[class_index], float(confidence)

    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        return None
