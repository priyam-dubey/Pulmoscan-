from pathlib import Path
from pulmoscan.Utils import load_yaml, create_directories
from pulmoscan.Entity import (
    DataIngestionConfig,
    BaseModelConfig,
    ModelTrainingConfig,
    ModelEvaluationConfig,
)

CONFIG_FILE = Path("Config/config.yaml")
PARAMS_FILE = Path("params.yaml")


class ConfigurationManager:
    """
    Central configuration manager.
    Reads config.yaml + params.yaml and builds typed config objects
    for each pipeline stage.
    """

    def __init__(
        self,
        config_path: Path = CONFIG_FILE,
        params_path: Path = PARAMS_FILE,
    ):
        self.cfg = load_yaml(config_path)
        self.params = load_yaml(params_path)
        create_directories([self.cfg.artifacts_root])

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    def get_data_ingestion_config(self) -> DataIngestionConfig:
        c = self.cfg.data_ingestion
        create_directories([c.root_dir])
        return DataIngestionConfig(
            root_dir=Path(c.root_dir),
            source_url=c.source_url,
            local_data_file=Path(c.local_data_file),
            unzip_dir=Path(c.unzip_dir),
        )

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    def get_base_model_config(self) -> BaseModelConfig:
        c = self.cfg.base_model
        p = self.params
        create_directories([c.root_dir])
        return BaseModelConfig(
            root_dir=Path(c.root_dir),
            base_model_path=Path(c.base_model_path),
            updated_model_path=Path(c.updated_model_path),
            params_image_size=p.IMAGE_SIZE,
            params_learning_rate=p.LEARNING_RATE,
            params_include_top=p.INCLUDE_TOP,
            params_weights=p.WEIGHTS,
            params_classes=p.CLASSES,
        )

    # ── Stage 3 ───────────────────────────────────────────────────────────────
    def get_model_training_config(self) -> ModelTrainingConfig:
        c = self.cfg.model_training
        p = self.params
        bm = self.cfg.base_model
        create_directories([c.root_dir])
        return ModelTrainingConfig(
            root_dir=Path(c.root_dir),
            trained_model_path=Path(c.trained_model_path),
            updated_base_model_path=Path(bm.updated_model_path),
            training_data=Path(self.cfg.data_ingestion.unzip_dir) / "chest_xray",
            params_epochs=p.EPOCHS,
            params_batch_size=p.BATCH_SIZE,
            params_augmentation=p.AUGMENTATION,
            params_image_size=p.IMAGE_SIZE,
        )

    # ── Stage 4 ───────────────────────────────────────────────────────────────
    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        c = self.cfg.model_evaluation
        p = self.params
        return ModelEvaluationConfig(
            trained_model_path=Path(c.trained_model_path),
            training_data=Path(c.training_data),
            params_image_size=p.IMAGE_SIZE,
            params_batch_size=p.BATCH_SIZE,
            metric_file_name=Path(c.metric_file_name),
            mlflow_uri=c.mlflow_uri,
            all_params=dict(p),
        )
