from src.data_loader import load_dataset
from src.train_model import train_model
from src.inference import predict_image

# Configs
IMAGE_DIR = r"G:\working2023\AI study\pump_api_project\data\data"
MODEL_PATH = "models/pump_classifier.keras"
TEST_IMAGE = r"C:\Users\12445\Downloads\MicrosoftTeams-image (2).png"
CLASS_NAMES = ['SplitCase', 'EndSuction', 'VerticalTurbine']

def main():
    print("Loading dataset...")
    x_data, y_data, label_map = load_dataset(IMAGE_DIR)

    print("Training model...")
    model, accuracy = train_model(x_data, y_data, MODEL_PATH)

    print("Running inference...")
    predict_image(MODEL_PATH, TEST_IMAGE, CLASS_NAMES)

if __name__ == "__main__":
    main()
