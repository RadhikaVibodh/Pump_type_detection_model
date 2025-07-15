import os
import time
from src.data_loader import load_dataset
from src.train_model import train_model
from src.inference import predict_image

IMAGE_DIR = r"data"
MODEL_PATH = "models/pump_classifier.keras"
TEST_IMAGE = r"G:\working2023\AI study\pump_api_project\test.jpg"
CLASS_NAMES = ['SplitCase', 'EndSuction', 'VerticalTurbine']

def is_data_newer_than_model(image_dir, model_path):
    model_mtime = os.path.getmtime(model_path) if os.path.exists(model_path) else 0
    for root, _, files in os.walk(image_dir):
        for fname in files:
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                fpath = os.path.join(root, fname)
                if os.path.getmtime(fpath) > model_mtime:
                    return True
    return False

def main():
    start_time = time.time()
    print("⏳ Loading dataset...")
    x_data, y_data, label_map = load_dataset(IMAGE_DIR)
    print(f"✅ Dataset loaded in {time.time() - start_time:.2f} seconds")

    if is_data_newer_than_model(IMAGE_DIR, MODEL_PATH):
        print("⏳ Training model (new data detected)...")
        model, accuracy, history = train_model(x_data, y_data, MODEL_PATH)

        # Plot training loss
        import matplotlib.pyplot as plt
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history.get('val_loss', []), label='Validation Loss')
        plt.title("Training Loss Over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid()
        plt.savefig("models/training_loss.png")
        plt.show()

        print(f"✅ Model trained in {time.time() - start_time:.2f} seconds with accuracy {accuracy:.2f}")
    else:
        print("✅ Model already up to date. Skipping training.")

    #start_time = time.time()
    #print("⏳ Training model...")
    #model, accuracy = train_model(x_data, y_data, MODEL_PATH)
    #print(f"✅ Model trained in {time.time() - start_time:.2f} seconds with accuracy {accuracy:.2f}")

    start_time = time.time()
    print("⏳ Running inference...")
    predict_image(MODEL_PATH, TEST_IMAGE, CLASS_NAMES)
    print(f"✅ Inference done in {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    main()
