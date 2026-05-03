from pulmoscan.Logger import logger
from pulmoscan.Config import ConfigurationManager
from pulmoscan.Components import DataIngestion

STAGE = "Stage 01 — Data Ingestion"


class DataIngestionPipeline:
    def __init__(self):
        pass

    def run(self):
        cfg_manager = ConfigurationManager()
        config = cfg_manager.get_data_ingestion_config()
        ingestion = DataIngestion(config)
        ingestion.run()


if __name__ == "__main__":
    try:
        logger.info(f"{'='*20} {STAGE} started {'='*20}")
        pipeline = DataIngestionPipeline()
        pipeline.run()
        logger.info(f"{'='*20} {STAGE} completed {'='*20}\n")
    except Exception as e:
        logger.exception(e)
        raise e
