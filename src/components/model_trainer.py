import os
import sys
from dataclasses import dataclass


from src.exception import CustomException
from src.logger import logging

from src.utils import (
    save_object,
    evaluate_models,
    train_and_select_best_model,
    save_metrics,
    save_confusion_matrix,
    save_feature_importance
)

from src.config.model_config import MODEL_CONFIGS

from src.config.rating_buckets import ARTIFACT_DIR

@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join(ARTIFACT_DIR, "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    # =====================================================
    # MAIN MODEL TRAINING PIPELINE
    # =====================================================
    def initiate_model_trainer(
        self,
        train_array,
        test_array,
        feature_names,
        num_top_k_models=3,
    ):

        try:
            logging.info("Starting model training pipeline")

            # Split features and target
            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]

            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            logging.info(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

            # baseline model registry
            baseline_models = {
                model_name: config["baseline_model"]
                for model_name, config in MODEL_CONFIGS.items()
            }

        
            # Evaluate baseline models
            model_report = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                models=baseline_models,
                cv=5,
                scoring_metric="f1_macro"
            )

            logging.info(f"Baseline model evaluation report: {model_report}")

            # Select top 3 models
            sorted_models = sorted(model_report.items(), key= lambda x: x[1], reverse=True)
            top_k_models = sorted_models[:num_top_k_models]

            logging.info(f"Top {num_top_k_models} models: {top_k_models}")

            # Train and select best model
            (
                best_model,
                best_model_name,
                final_results
            ) = train_and_select_best_model(
                top_models=top_k_models,
                model_configs=MODEL_CONFIGS,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                feature_names=feature_names,
                cv=5,
                n_trials=50,
                scoring_metric="f1_macro"
            )

            # Save best model
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            logging.info(f"Best model saved at {self.model_trainer_config.trained_model_file_path}")
            logging.info(f"Final evaluation results: {final_results}")

            return best_model, best_model_name, final_results
  
        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":

    from src.components.data_transformation import (
        DataTransformation
    )

    from src.config.rating_buckets import (
        ARTIFACT_DIR,
        BUCKET_VERSION
    )

    logging.info("=" * 60)
    logging.info(
        f"RUNNING {BUCKET_VERSION}-BUCKET MODEL TRAINING PIPELINE"
    )
    logging.info("=" * 60)

    # =====================================================
    # DATA TRANSFORMATION
    # =====================================================

    logging.info(
        "Starting data transformation..."
    )

    transformation = DataTransformation()

    train_arr, test_arr, _, feature_names = (
        transformation
        .initiate_data_transformation(
            os.path.join(
                ARTIFACT_DIR,
                "train.csv"
            ),
            os.path.join(
                ARTIFACT_DIR,
                "test.csv"
            )
        )
    )

    logging.info(
        "Data transformation completed successfully"
    )

    # =====================================================
    # MODEL TRAINING
    # =====================================================

    logging.info(
        "Starting model training..."
    )

    trainer = ModelTrainer()

    (
        best_model,
        best_model_name,
        final_results

    ) = trainer.initiate_model_trainer(
        train_arr,
        test_arr,
        feature_names,
    )

    # =====================================================
    # FINAL LOGGING
    # =====================================================

    logging.info("=" * 60)

    logging.info(
        f"{BUCKET_VERSION}-bucket training completed"
    )

    logging.info(
        f"Best model selected: {best_model_name}"
    )

    logging.info("=" * 60)

    # =====================================================
    # PRINT RESULTS
    # =====================================================

    print("\n==================================================")
    print(f"{BUCKET_VERSION}-BUCKET RESULTS")
    print("==================================================")

    print("\nBest Model:")
    print(best_model_name)

    print("\nFinal Results:")
    print(final_results)
