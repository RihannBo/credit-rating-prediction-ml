import sys

from src.logger import logging
from src.exception import CustomException

from src.config.rating_buckets import (
    BUCKET_VERSION,
    ARTIFACT_DIR
)

from src.components.data_ingestion import DataIngestion
from src.components.data_enrichment import DataEnrichment
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

# =====================================================
# TRAINING PIPELINE
# =====================================================

def run_training_pipeline():

    try:

        logging.info("=" * 60)

        logging.info(f"Starting {BUCKET_VERSION}-Bucket Credit Rating Pipeline")
        logging.info(f"Artifacts Directory: {ARTIFACT_DIR}")

        logging.info("=" * 60)

        # =================================================
        # DATA INGESTION
        # =================================================

        logging.info("Starting Data Ingestion...")

        ingestion = DataIngestion()

        raw_data_path = ingestion.initiate_data_ingestion()

        logging.info(f"Raw dataset saved at: {raw_data_path}")

        # =================================================
        # DATA ENRICHMENT
        # =================================================

        logging.info("Starting Data Enrichment...")

        enrichment = DataEnrichment()

        train_path, test_path = enrichment.initiate_data_enrichment()

        logging.info("Data enrichment completed")


        # =================================================
        # DATA TRANSFORMATION
        # =================================================

        logging.info("Starting Data Transformation...")

        transformation = DataTransformation()

        (
            train_arr,
            test_arr,
            _,
            feature_names
        ) = transformation.initiate_data_transformation(
            train_path,
            test_path
        )

        logging.info("Data transformation completed")

        # =================================================
        # MODEL TRAINING
        # =================================================

        logging.info("Starting Model Training...")

        trainer = ModelTrainer()

        (
            best_model,
            best_model_name,
            final_results
        ) = trainer.initiate_model_trainer(
            train_arr,
            test_arr,
            feature_names
        )

       
        logging.info("=" * 60)

        logging.info(f"Best Model: {best_model_name}")
        logging.info(f"Final Results:\n{final_results}")

        logging.info("=" * 60)

        logging.info("Pipeline completed successfully")

    except Exception as e:

        logging.error("Pipeline execution failed")

        raise CustomException(e, sys)

# =====================================================
# MAIN ENTRY POINT
# =====================================================

if __name__ == "__main__":

    run_training_pipeline()