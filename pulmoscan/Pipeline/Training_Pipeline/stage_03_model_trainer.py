from pulmoscan.Logger import logger
from pulmoscan.Config import ConfigurationManager
from pulmoscan.Components import ModelTrainer

STAGE = "Stage 03 — Model Training"


class ModelTrainingPipeline:
    def __init__(self):
        pass

    def run(self):
        cfg_manager = ConfigurationManager()
        config = cfg_manager.get_model_training_config()
        trainer = ModelTrainer(config)
        trainer.run()


if __name__ == "__main__":
    try:
        logger.info(f"{'='*20} {STAGE} started {'='*20}")
        pipeline = ModelTrainingPipeline()
        pipeline.run()
        logger.info(f"{'='*20} {STAGE} completed {'='*20}\n")
    except Exception as e:
        logger.exception(e)
        raise e
