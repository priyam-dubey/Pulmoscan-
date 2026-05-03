from pulmoscan.Logger import logger
from pulmoscan.Config import ConfigurationManager
from pulmoscan.Components import BaseModelBuilder

STAGE = "Stage 02 — Base Model Preparation"


class BaseModelPipeline:
    def __init__(self):
        pass

    def run(self):
        cfg_manager = ConfigurationManager()
        config = cfg_manager.get_base_model_config()
        builder = BaseModelBuilder(config)
        builder.run()


if __name__ == "__main__":
    try:
        logger.info(f"{'='*20} {STAGE} started {'='*20}")
        pipeline = BaseModelPipeline()
        pipeline.run()
        logger.info(f"{'='*20} {STAGE} completed {'='*20}\n")
    except Exception as e:
        logger.exception(e)
        raise e
