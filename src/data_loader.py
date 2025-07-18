import os
import cv2 as cv
import numpy as np
from sklearn.model_selection import train_test_split

def load_image(image_path):
    image = cv.imread(image_path)
    if image is None:
        print(f"Warning: Failed to load image {image_path}")
        return None
    image = cv.resize(image, (128, 128))
    return image / 255.0

def load_data(image_dir, class_names, test_size=0.2):
    x_data, y_data, label_to_class = [], [], {}

    for class_index, class_name in enumerate(class_names):
        class_dir = os.path.join(image_dir, class_name)
        label_to_class[class_name] = class_index

        for img_file in os.listdir(class_dir):
            image_path = os.path.join(class_dir, img_file)
            image = load_image(image_path)
            if image is not None:
                x_data.append(image)
                y_data.append(class_index)

    x_data, y_data = np.array(x_data), np.array(y_data)
    return train_test_split(x_data, y_data, test_size=test_size, random_state=42), label_to_class
