import tensorflow as tf
import mlflow
import mlflow.keras
from urllib.parse import urlparse
from pathlib import Path

from pulmoscan.Logger import logger
from pulmoscan.Entity import ModelEvaluationConfig
from pulmoscan.Utils import write_json


class ModelEvaluator:
    """
    Evaluates the trained PulmoScan model on the test split,
    logs metrics + model artifact to MLflow / DagsHub.
    """

    def __init__(self, config: ModelEvaluationConfig):
        self.config = config

    def _build_test_generator(self):
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1.0 / 255
        )
        return datagen.flow_from_directory(
            directory=str(Path(self.config.training_data).parent / "test"),
            target_size=self.config.params_image_size[:2],
            batch_size=self.config.params_batch_size,
            class_mode="binary",
            shuffle=False,
        )

    def _load_model(self) -> tf.keras.Model:
        model = tf.keras.models.load_model(
            str(self.config.trained_model_path)
        )
        logger.info("Trained model loaded for evaluation.")
        return model

    def run(self):
        model = self._load_model()
        test_gen = self._build_test_generator()

        logger.info("Evaluating model on test set ...")
        loss, accuracy, auc = model.evaluate(test_gen)

        scores = {
            "test_loss": round(float(loss), 4),
            "test_accuracy": round(float(accuracy), 4),
            "test_auc": round(float(auc), 4),
        }
        logger.info(f"Evaluation scores: {scores}")

        # Persist locally
        write_json(self.config.metric_file_name, scores)

        # ── MLflow tracking ───────────────────────────────────────────────────
        mlflow.set_registry_uri(self.config.mlflow_uri)
        tracking_url_type = urlparse(mlflow.get_tracking_uri()).scheme

        with mlflow.start_run():
            mlflow.log_params(self.config.all_params)
            mlflow.log_metrics(scores)

            if tracking_url_type != "file":
                mlflow.keras.log_model(
                    model, "pulmoscan_model", registered_model_name="PulmoScanVGG16"
                )
            else:
                mlflow.keras.log_model(model, "pulmoscan_model")

        logger.info("MLflow run complete.")
