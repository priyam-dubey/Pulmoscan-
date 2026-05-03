import numpy as np
import tensorflow as tf
from pathlib import Path


TRAINED_MODEL_PATH = Path("Artifacts/model_training/pulmoscan_model.h5")
IMAGE_SIZE = (224, 224)
CLASS_LABELS = {0: "Normal", 1: "Pneumonia / Chest Disease Detected"}


class PredictionPipeline:
    """
    Loads the trained PulmoScan model and runs inference
    on a single chest X-ray image file.
    """

    def __init__(self, image_path: str):
        self.image_path = image_path
        self.model = tf.keras.models.load_model(str(TRAINED_MODEL_PATH))

    def _preprocess(self) -> np.ndarray:
        img = tf.keras.preprocessing.image.load_img(
            self.image_path, target_size=IMAGE_SIZE
        )
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        return img_array

    def predict(self) -> list[dict]:
        img_array = self._preprocess()
        raw_score = float(self.model.predict(img_array)[0][0])

        predicted_class = 1 if raw_score >= 0.5 else 0
        confidence = raw_score if predicted_class == 1 else 1 - raw_score

        return [
            {
                "prediction": CLASS_LABELS[predicted_class],
                "confidence": f"{confidence * 100:.1f}%",
                "raw_score": round(raw_score, 4),
            }
        ]
