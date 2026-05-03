import tensorflow as tf
from pathlib import Path
from pulmoscan.Logger import logger
from pulmoscan.Entity import BaseModelConfig


class BaseModelBuilder:
    """
    Loads VGG16 with ImageNet weights, freezes the convolutional base,
    and attaches a custom classification head for pulmonary disease detection.

    Architecture changes vs. original:
    - Uses functional API instead of sequential stacking for clarity
    - Adds Dropout(0.5) before final Dense to reduce overfitting
    - BatchNormalization added after Flatten for training stability
    """

    def __init__(self, config: BaseModelConfig):
        self.config = config

    def _load_base(self) -> tf.keras.Model:
        """Download/load VGG16 base without the top classification layer."""
        base = tf.keras.applications.VGG16(
            input_shape=self.config.params_image_size,
            weights=self.config.params_weights,
            include_top=self.config.params_include_top,
        )
        base.trainable = False  # Freeze conv layers — only train head
        logger.info(f"VGG16 base loaded. Trainable params: {base.count_params():,}")
        return base

    def _build_classification_head(
        self, base: tf.keras.Model
    ) -> tf.keras.Model:
        """Attach a custom classification head to the frozen VGG16 base."""
        inputs = tf.keras.Input(shape=self.config.params_image_size)
        x = base(inputs, training=False)
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dense(256, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.5)(x)

        # Binary or multi-class head
        if self.config.params_classes == 2:
            outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
        else:
            outputs = tf.keras.layers.Dense(
                self.config.params_classes, activation="softmax"
            )(x)

        model = tf.keras.Model(inputs, outputs, name="pulmoscan_vgg16")
        return model

    def _compile_model(self, model: tf.keras.Model) -> tf.keras.Model:
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=self.config.params_learning_rate
            ),
            loss=(
                "binary_crossentropy"
                if self.config.params_classes == 2
                else "categorical_crossentropy"
            ),
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
        )
        model.summary(print_fn=logger.info)
        return model

    def run(self):
        base = self._load_base()
        base.save(self.config.base_model_path)
        logger.info(f"Base model saved: {self.config.base_model_path}")

        full_model = self._build_classification_head(base)
        full_model = self._compile_model(full_model)
        full_model.save(self.config.updated_model_path)
        logger.info(f"Full model saved: {self.config.updated_model_path}")
