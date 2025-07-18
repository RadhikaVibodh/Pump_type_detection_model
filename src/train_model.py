import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import load_model

MODEL_PATH = 'models/pump_classifier.keras'

def build_model(num_classes):
    base_model = MobileNetV2(input_shape=(128, 128, 3), include_top=False, weights='imagenet')
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def train_model(x_train, y_train, x_val, y_val, class_names):
    if os.path.exists(MODEL_PATH):
        print("✅ Model already exists. Skipping training.")
        return load_model(MODEL_PATH)

    model = build_model(num_classes=len(class_names))
    model.fit(x_train, y_train, epochs=30, validation_data=(x_val, y_val), batch_size=32)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)
    print("✅ Model trained and saved.")
    return model
