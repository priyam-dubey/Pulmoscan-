import tensorflow as tf
from pathlib import Path
from pulmoscan.Logger import logger
from pulmoscan.Entity import ModelTrainingConfig


class ModelTrainer:
    """
    Trains the PulmoScan model using ImageDataGenerator with
    optional augmentation. Includes EarlyStopping + ReduceLROnPlateau
    callbacks for robust training — added vs. original implementation.
    """

    def __init__(self, config: ModelTrainingConfig):
        self.config = config

    def _build_data_generators(self):
        img_size = self.config.params_image_size[:2]  # (H, W)
        batch_size = self.config.params_batch_size

        if self.config.params_augmentation:
            train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
                rescale=1.0 / 255,
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.15,
                zoom_range=0.15,
                horizontal_flip=True,
                fill_mode="nearest",
                validation_split=0.2,
            )
        else:
            train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
                rescale=1.0 / 255,
                validation_split=0.2,
            )

        train_gen = train_datagen.flow_from_directory(
            directory=str(self.config.training_data / "train"),
            target_size=img_size,
            batch_size=batch_size,
            class_mode="binary",
            subset="training",
            shuffle=True,
            seed=42,
        )

        val_gen = train_datagen.flow_from_directory(
            directory=str(self.config.training_data / "train"),
            target_size=img_size,
            batch_size=batch_size,
            class_mode="binary",
            subset="validation",
            shuffle=False,
        )

        logger.info(
            f"Training samples: {train_gen.samples} | Validation samples: {val_gen.samples}"
        )
        return train_gen, val_gen

    def _get_callbacks(self):
        return [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(self.config.trained_model_path),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
        ]

    def run(self):
        logger.info("Loading compiled model for training ...")
        model = tf.keras.models.load_model(
            str(self.config.updated_base_model_path)
        )

        train_gen, val_gen = self._build_data_generators()
        callbacks = self._get_callbacks()

        logger.info(
            f"Starting training | Epochs: {self.config.params_epochs} | "
            f"Batch size: {self.config.params_batch_size}"
        )

        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=self.config.params_epochs,
            callbacks=callbacks,
        )

        # Best epoch metrics
        best_val_acc = max(history.history["val_accuracy"])
        best_val_loss = min(history.history["val_loss"])
        logger.info(
            f"Training complete | Best val_accuracy: {best_val_acc:.4f} | "
            f"Best val_loss: {best_val_loss:.4f}"
        )

        model.save(str(self.config.trained_model_path))
        logger.info(f"Trained model saved: {self.config.trained_model_path}")
