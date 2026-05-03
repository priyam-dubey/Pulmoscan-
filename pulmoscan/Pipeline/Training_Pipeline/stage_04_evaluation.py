from pulmoscan.Logger import logger
from pulmoscan.Config import ConfigurationManager
from pulmoscan.Components import ModelEvaluator

STAGE = "Stage 04 — Model Evaluation"


class EvaluationPipeline:
    def __init__(self):
        pass

    def run(self):
        cfg_manager = ConfigurationManager()
        config = cfg_manager.get_model_evaluation_config()
        evaluator = ModelEvaluator(config)
        evaluator.run()


if __name__ == "__main__":
    try:
        logger.info(f"{'='*20} {STAGE} started {'='*20}")
        pipeline = EvaluationPipeline()
        pipeline.run()
        logger.info(f"{'='*20} {STAGE} completed {'='*20}\n")
    except Exception as e:
        logger.exception(e)
        raise e
