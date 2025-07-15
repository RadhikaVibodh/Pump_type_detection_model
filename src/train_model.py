import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

def build_model():
    tf.random.set_seed(1)
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128,128,1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu', padding="SAME"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu', padding="SAME"),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def train_model(x_data, y_data, model_path='models/pump_classifier.keras'):
    x_train, x_test, y_train, y_test = train_test_split(x_data, y_data, test_size=0.2, random_state=42)
   
    model = build_model()

    history = model.fit(
        x_train, y_train,
        batch_size=32,
        epochs=50,
        validation_data=(x_test, y_test)
    )
    #model.fit(x_train, y_train, batch_size=32, epochs=50, validation_data=(x_test, y_test))

    loss, accuracy = model.evaluate(x_test, y_test)
    print(f"Loss: {loss}")
    print(f"Accuracy: {accuracy}")

    model.save(model_path)
    return model, accuracy, history
