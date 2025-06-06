import os
import cv2 as cv
import numpy as np

def load_image(image_path):
    image = cv.imread(image_path)
    if image is None:
        print(f"Error: Could not read image at {image_path}")
        return None
    image = cv.resize(image, (64, 64))
    image = image / 255.0
    return image

def load_dataset(image_dir, exclude_folder="Input_folder"):
    x_data, y_data = [], []
    label_to_class = {}

    for class_index, class_name in enumerate(os.listdir(image_dir)):
        if class_name == exclude_folder:
            continue
        class_dir = os.path.join(image_dir, class_name)
        label_to_class[class_name] = class_index

        for image_file in os.listdir(class_dir):
            image_path = os.path.join(class_dir, image_file)
            image = load_image(image_path)
            if image is not None:
                x_data.append(image)
                y_data.append(class_index)

    return np.array(x_data), np.array(y_data), label_to_class
