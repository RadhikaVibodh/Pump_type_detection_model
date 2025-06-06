# predict.py

from src.inference import predict_image

# Configurations
MODEL_PATH = "models/pump_classifier.keras"
TEST_IMAGE = r"C:\Users\12445\Downloads\MicrosoftTeams-image (2).png"
CLASS_NAMES = ['SplitCase', 'EndSuction', 'VerticalTurbine']

def main():
    print("Running inference...")
    predict_image(MODEL_PATH, TEST_IMAGE, CLASS_NAMES)

if __name__ == "__main__":
    main()
