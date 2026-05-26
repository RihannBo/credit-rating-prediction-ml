import os
import sys
import pandas as pd
import numpy as np
from dataclasses import dataclass

from src.exception import CustomException
from src.logger import logging

from src.config.rating_buckets import BUCKET_VERSION, ARTIFACT_DIR

@dataclass
class DataIngestionConfig:
    raw_data_path: str = os.path.join(ARTIFACT_DIR, 'raw.csv')

class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion component")
        try:
            df = pd.read_csv(
                "data/dax_mdax_sdax_ratings.csv",
                sep=";",
                encoding="cp1252"
            )

            logging.info(
                f"Dataset loaded successfully with shape: {df.shape}"
            )
            # Standarize Column Names
            df.columns = (
                df.columns
                .str.strip()
                .str.lower()
                .str.replace(" ", "_")
            )

            logging.info("Column names standardized successfully")

            # Remove Duplicate Rows
            if df.duplicated().sum() > 0:
                initial_rows = df.shape[0]
                df = df.drop_duplicates()
                logging.info(
                    f"Removed {initial_rows - df.shape[0]} duplicate rows"
                )

            else:
                logging.info("No duplicate rows found")
            
            # Replace Invalid Ratings
            invalid_ratings = ["-", "", "NR"]
            df["credit_rating"] = df["credit_rating"].replace(invalid_ratings, np.nan)

            logging.info("Invalid rating values replaced with NaN")

            # Validate Required Columns
            required_columns = ["ticker", "index", "credit_rating"]

            missing_cols = [
                col for col in required_columns
                if col not in df.columns
            ]

            if missing_cols:
                raise ValueError(
                    f"Missing required columns: {missing_cols}"
                )

            logging.info("Required columns present in dataset")
            
            # Create Artifacts Folder
            os.makedirs(
                os.path.dirname(self.ingestion_config.raw_data_path),
                exist_ok=True
            )

            # Save Raw Dataset
            df.to_csv(self.ingestion_config.raw_data_path, index=False)

            logging.info(
                f"Raw data saved successfully to {self.ingestion_config.raw_data_path}"
            )

            return self.ingestion_config.raw_data_path
            
        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    obj = DataIngestion()
    raw_data_path = obj.initiate_data_ingestion()
    print(raw_data_path)