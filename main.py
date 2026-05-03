"""
PulmoScan — Training Pipeline Orchestrator
Runs all four stages in sequence: Ingest → Build Model → Train → Evaluate
"""
from pulmoscan.Logger import logger
from pulmoscan.Pipeline.Training_Pipeline import (
    DataIngestionPipeline,
    BaseModelPipeline,
    ModelTrainingPipeline,
    EvaluationPipeline,
)

STAGES = [
    ("Stage 01 — Data Ingestion",          DataIngestionPipeline),
    ("Stage 02 — Base Model Preparation",  BaseModelPipeline),
    ("Stage 03 — Model Training",          ModelTrainingPipeline),
    ("Stage 04 — Model Evaluation",        EvaluationPipeline),
]

if __name__ == "__main__":
    for stage_name, PipelineClass in STAGES:
        try:
            logger.info(f"\n{'='*25} {stage_name} STARTED {'='*25}")
            pipeline = PipelineClass()
            pipeline.run()
            logger.info(f"{'='*25} {stage_name} COMPLETED {'='*25}\n")
        except Exception as e:
            logger.exception(e)
            raise e
