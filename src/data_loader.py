import os
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import random

def load_image(image_path):
    image = cv.imread(image_path, cv.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Error: Could not read image at {image_path}")
        return None
    image = cv.resize(image, (128, 128))
  #  image = image / 255.0
    image = image.astype(np.float32) / 255.0  # Normalize to [0, 1]
    image = np.expand_dims(image, axis=-1) 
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
import matplotlib.pyplot as plt

# Load the dataset
image_dir = "data"  # <- replace with actual path
x_data, y_data, label_to_class = load_dataset(image_dir)

# Create reverse mapping from label to class name
#class_names = {v: k for k, v in label_to_class.items()}



# Display first 16 images with labels
def show_sample_images(x_data, y_data, class_names, num_images=16):
    plt.figure(figsize=(8, 8))

    indices = random.sample(range(len(x_data)), min(num_images, len(x_data)))  # Randomly select

    for i, idx in enumerate(indices):
        plt.subplot(4, 4, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.imshow(x_data[idx].squeeze(), cmap=plt.cm.binary)
        label = y_data[idx]
        plt.xlabel(class_names.get(label, f"Unknown Label: {label}"))

    plt.tight_layout()
    plt.show()

    x_data, y_data, label_to_class = load_dataset(image_dir)
class_names = {v: k for k, v in label_to_class.items()}

# Show random mixed-class samples
show_sample_images(x_data, y_data, class_names)