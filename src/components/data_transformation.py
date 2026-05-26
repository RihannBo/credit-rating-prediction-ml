import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

from src.custom_transformers import (
    DropColumnsTransformer,
    IndexMedianImputer,
    Winsorizer,
)

from src.config.rating_buckets import ARTIFACT_DIR

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join(ARTIFACT_DIR, "preprocessor.pkl")
    label_encoder_obj_file_path = os.path.join(ARTIFACT_DIR, "label_encoder.pkl")


class DataTransformation:

    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    # =====================================================
    # MAIN TRANSFORMATION PIPELINE
    # =====================================================

    def initiate_data_transformation(self, train_path, test_path):
        try:
            # Load Data
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            logging.info("Train and test datasets loaded")

            # Feature Definitions
            numerical_features = [
                "debt_to_equity", "long_term_debt_ratio", "total_debt_to_ebitda",
                "quick_ratio", "operating_margin", "net_profit_margin",
                "return_on_assets", "revenue_growth_yoy", "interest_coverage_ratio",
                "ocf_to_total_debt", "fcf_margin", "log_total_assets", "stock_volatility_1y"
            ]

            categorical_features = ["sector", "index"]
            target_column = "rating_bucket"

            feature_columns = list(
                dict.fromkeys(numerical_features + ["index"] + categorical_features)
            )

            X_train = train_df[feature_columns].copy()
            X_test = test_df[feature_columns].copy()

            y_train = train_df[target_column]
            y_test = test_df[target_column]
            logging.info("Feature matrices created")

            # Target Encoding
            label_encoder = LabelEncoder()
            y_train_encoded = label_encoder.fit_transform(y_train)
            y_test_encoded = label_encoder.transform(y_test)
            logging.info("Target encoding completed")

            save_object(self.data_transformation_config.label_encoder_obj_file_path, label_encoder)

            # =====================================================
            # CLEAN NUMERICAL PIPELINE FLOW
            # =====================================================
            # To avoid dropping tracking columns mid-pipeline and breaking ColumnTransformer tracking,
            # we isolate RobustScaler to scale ONLY the pure numerical features using an inner router.
            numerical_pipeline = Pipeline(
                steps=[
                    (
                        "index_imputer",
                        IndexMedianImputer(numeric_features=numerical_features, index_column="index")
                    ),
                    (
                        "winsorizer",
                        Winsorizer(numeric_features=numerical_features, lower_quantile=0.01, upper_quantile=0.99)
                    ),
                    (
                        "scaler_selector",
                        ColumnTransformer(
                            transformers=[
                                # Explicitly scale only the numbers, avoiding the string 'index'
                                ("numeric_scaler", RobustScaler(), numerical_features)
                            ],
                            # Crucial: This cleanly drops the 'index' string right here!
                            # It fulfills the requirement natively without throwing size mismatches.
                            remainder="drop" 
                        )
                    )
                ]
            )

            # Categorical Pipeline
            categorical_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
                ]
            )

            # Master Column Router
            preprocessor = ColumnTransformer(
                transformers=[
                    ("numerical_pipeline", numerical_pipeline, numerical_features + ["index"]),
                    ("categorical_pipeline", categorical_pipeline, categorical_features)
                ],
                remainder="drop"
            )

            logging.info("Preprocessing pipeline created")

            # Execute Pipelines
            X_train_processed = preprocessor.fit_transform(X_train)
            X_test_processed = preprocessor.transform(X_test)
            logging.info("Feature preprocessing completed")

            save_object(self.data_transformation_config.preprocessor_obj_file_path, preprocessor)

            # Final Stack Creation
            train_arr = np.c_[X_train_processed, y_train_encoded]
            test_arr = np.c_[X_test_processed, y_test_encoded]

            # Feature names
            feature_names = preprocessor.get_feature_names_out().tolist()

            logging.info("Data transformation completed successfully")

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
                feature_names
            )

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    data_transformation = DataTransformation()
   
    train_arr, test_arr, _, feature_names = (
        data_transformation.initiate_data_transformation(
            os.path.join(ARTIFACT_DIR, "train.csv"),
            os.path.join(ARTIFACT_DIR, "test.csv"),
        )
    )

    print("Train Array Shape:", train_arr.shape)
    print("Test Array Shape:", test_arr.shape)
    print("Feature count:", len(feature_names))