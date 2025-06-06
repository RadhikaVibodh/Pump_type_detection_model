import time
from src.data_loader import load_dataset
from src.train_model import train_model
from src.inference import predict_image

IMAGE_DIR = r"data"
MODEL_PATH = "models/pump_classifier.keras"
TEST_IMAGE = r"C:\Users\12445\Downloads\MicrosoftTeams-image (2).png"
CLASS_NAMES = ['SplitCase', 'EndSuction', 'VerticalTurbine']

def main():
    start_time = time.time()
    print("⏳ Loading dataset...")
    x_data, y_data, label_map = load_dataset(IMAGE_DIR)
    print(f"✅ Dataset loaded in {time.time() - start_time:.2f} seconds")

    start_time = time.time()
    print("⏳ Training model...")
    model, accuracy = train_model(x_data, y_data, MODEL_PATH)
    print(f"✅ Model trained in {time.time() - start_time:.2f} seconds with accuracy {accuracy:.2f}")

    start_time = time.time()
    print("⏳ Running inference...")
    predict_image(MODEL_PATH, TEST_IMAGE, CLASS_NAMES)
    print(f"✅ Inference done in {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    main()
