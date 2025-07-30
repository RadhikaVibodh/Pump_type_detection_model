from src.data_loader import load_data
from src.train_model import train_model
from src.inference import predict_image

image_dir = 'G:\working2023\AI study\pump_api_project\Project\data'
class_names = ['EndSuction', 'VerticalTurbine', 'SplitCase']
(x_train, x_val, y_train, y_val), label_to_class = load_data(image_dir, class_names)

model = train_model(x_train, y_train, x_val, y_val, class_names)
predict_image(r"G:\working2023\AI study\pump_api_project\Project\test\test7.jpg", "models/pump_classifier.keras", class_names)