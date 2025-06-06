import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

def predict_image(model_path, image_path, class_names):
    model = tf.keras.models.load_model(model_path)

    img = cv.imread(image_path)
    resized = cv.resize(img, (64, 64))
    resized = cv.cvtColor(resized, cv.COLOR_BGR2RGB)
    

    prediction = model.predict(np.array([resized]) / 255)
    index = np.argmax(prediction)
    print(f'Prediction: {class_names[index]}')
    plt.imshow(resized, cmap=plt.cm.binary)
    plt.show()
    return class_names[index]
