import os
import sys

from dataclasses import dataclass

import pandas as pd

from src.logger import logging
from src.exception import CustomException

from src.utils import load_object

from src.config.rating_buckets import (
    ARTIFACT_DIR
)

# Must match feature_columns in DataTransformation.initiate_data_transformation
FEATURE_COLUMNS = [
    "debt_to_equity",
    "long_term_debt_ratio",
    "total_debt_to_ebitda",
    "quick_ratio",
    "operating_margin",
    "net_profit_margin",
    "return_on_assets",
    "revenue_growth_yoy",
    "interest_coverage_ratio",
    "ocf_to_total_debt",
    "fcf_margin",
    "log_total_assets",
    "stock_volatility_1y",
    "index",
    "sector",
]


# =====================================================
# PREDICTION PIPELINE CONFIG
# =====================================================

@dataclass
class PredictionPipelineConfig:

    model_path: str = os.path.join(ARTIFACT_DIR, "model.pkl")
    preprocessor_path: str = os.path.join(ARTIFACT_DIR, "preprocessor.pkl")
    label_encoder_path: str = os.path.join(ARTIFACT_DIR, "label_encoder.pkl")
    prediction_output_path: str = os.path.join(ARTIFACT_DIR, "predictions.csv")


# =====================================================
# PREDICTION PIPELINE
# =====================================================

class PredictionPipeline:

    def __init__(self):

        self.config = PredictionPipelineConfig()

    # =================================================
    # LOAD ARTIFACTS
    # =================================================

    def load_artifacts(self):

        try:

            logging.info("Loading model, preprocessor, and label encoder")

            model = load_object(self.config.model_path)
            preprocessor = load_object(self.config.preprocessor_path)
            label_encoder = load_object(self.config.label_encoder_path)

            logging.info("Artifacts loaded successfully")

            return model, preprocessor, label_encoder

        except Exception as e:

            raise CustomException(e, sys)

    # =================================================
    # LOAD INPUT DATA
    # =================================================

    def load_input_data(self, input_path):

        try:

            logging.info(f"Loading input data from: {input_path}")

            df = pd.read_csv(input_path)

            logging.info(f"Input shape: {df.shape}")

            return df

        except Exception as e:

            raise CustomException(e, sys)

    # =================================================
    # GENERATE PREDICTIONS
    # =================================================

    def predict(self, input_path):

        try:

            model, preprocessor, label_encoder = self.load_artifacts()
            df = self.load_input_data(input_path)

            missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
            if missing:
                raise ValueError(
                    f"Input is missing required feature columns: {missing}"
                )

            logging.info("Applying preprocessing pipeline")

            X = df[FEATURE_COLUMNS]
            transformed_data = preprocessor.transform(X)

            logging.info("Generating predictions")

            predictions_encoded = model.predict(transformed_data).ravel()
            probabilities = model.predict_proba(transformed_data)

            predictions = label_encoder.inverse_transform(
                predictions_encoded.astype(int)
            )

            result_df = df.copy()
            result_df["predicted_rating_bucket"] = predictions
            result_df["prediction_confidence"] = probabilities.max(axis=1)

            logging.info("Saving prediction results")

            result_df.to_csv(self.config.prediction_output_path, index=False)

            logging.info(
                f"Predictions saved at: {self.config.prediction_output_path}"
            )

            return result_df

        except Exception as e:

            raise CustomException(e, sys)


# =====================================================
# MAIN ENTRY POINT
# =====================================================

if __name__ == "__main__":

    try:
        input_path = os.path.join(ARTIFACT_DIR, "test.csv")

        pipeline = PredictionPipeline()
        predictions = pipeline.predict(input_path)

        print("\nPredictions completed successfully.")
        print(predictions.head())

    except Exception as e:

        raise CustomException(e, sys)
