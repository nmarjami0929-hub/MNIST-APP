import numpy as np
from tensorflow.keras.models import load_model

class Predictor:
    def __init__(self, model_path):
        # Charge le modèle de Deep Learning
        self.model = load_model(model_path)

    def predict(self, image):
        # Effectue la prédiction
        prediction = self.model.predict(image)[0]
        predicted_class = np.argmax(prediction)
        confidence = prediction[predicted_class]
        
        return predicted_class, confidence