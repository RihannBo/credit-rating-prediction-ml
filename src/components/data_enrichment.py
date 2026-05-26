import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

from tqdm import tqdm
from sklearn.model_selection import (
    train_test_split
)

from src.exception import CustomException
from src.logger import logging
from src.utils import (
    safe_divide,
    calculate_stock_volatility
)

from src.config.rating_buckets import RATING_BUCKET_MAP, ARTIFACT_DIR

@dataclass
class DataEnrichmentConfig:

    raw_data_path: str = os.path.join(
        ARTIFACT_DIR,
        "raw.csv"
    )

    enriched_data_path: str = os.path.join(
        ARTIFACT_DIR,
        "enriched.csv"
    )

    train_data_path: str = os.path.join(
        ARTIFACT_DIR,
        "train.csv"
    )

    test_data_path: str = os.path.join(
        ARTIFACT_DIR,
        "test.csv"
    )


class DataEnrichment:

    def __init__(self):

        self.enrichment_config = (
            DataEnrichmentConfig()
        )

    # =====================================================
    # FEATURE EXTRACTION
    # =====================================================

    def extract_financial_features(
        self,
        ticker_symbol
    ):

        try:

            ticker = yf.Ticker(
                ticker_symbol
            )

            info = ticker.info

            # =================================================
            # LEVERAGE & CAPITAL STRUCTURE
            # =================================================

            raw_de = info.get(
                "debtToEquity",
                np.nan
            )

            debt_to_equity = (
                raw_de / 100.0
                if pd.notnull(raw_de)
                else np.nan
            )

            total_debt = info.get(
                "totalDebt",
                np.nan
            )

            ebitda = info.get(
                "ebitda",
                np.nan
            )

            total_debt_to_ebitda = (
                safe_divide(
                    total_debt,
                    ebitda
                )
            )

            # =================================================
            # LIQUIDITY
            # =================================================

            quick_ratio = info.get(
                "quickRatio",
                np.nan
            )

            # =================================================
            # PROFITABILITY
            # =================================================

            operating_margin = info.get(
                "operatingMargins",
                np.nan
            )

            net_profit_margin = info.get(
                "profitMargins",
                np.nan
            )

            return_on_assets = info.get(
                "returnOnAssets",
                np.nan
            )

            revenue_growth_yoy = info.get(
                "revenueGrowth",
                np.nan
            )

            # =================================================
            # CASH FLOW COVERAGE
            # =================================================

            operating_cashflow = info.get(
                "operatingCashflow",
                np.nan
            )

            free_cashflow = info.get(
                "freeCashflow",
                np.nan
            )

            total_revenue = info.get(
                "totalRevenue",
                np.nan
            )

            ocf_to_total_debt = (
                safe_divide(
                    operating_cashflow,
                    total_debt
                )
            )

            fcf_margin = (
                safe_divide(
                    free_cashflow,
                    total_revenue
                )
            )

            # =================================================
            # SIZE & MARKET RISK
            # =================================================

            sector = info.get(
                "sector",
                np.nan
            )

            stock_volatility_1y = (
                calculate_stock_volatility(
                    ticker
                )
            )

            # =================================================
            # RAW FINANCIAL STATEMENTS
            # =================================================

            bal_sheet = ticker.balance_sheet

            financials = ticker.financials

            # =================================================
            # TOTAL ASSETS
            # =================================================

            total_assets = np.nan

            try:

                if (
                    bal_sheet is not None
                    and not bal_sheet.empty
                    and "Total Assets"
                    in bal_sheet.index
                ):

                    total_assets = (
                        bal_sheet
                        .loc["Total Assets"]
                        .iloc[0]
                    )

            except Exception:

                total_assets = np.nan

            # =================================================
            # LOG TOTAL ASSETS
            # =================================================

            log_total_assets = (
                np.log(total_assets)
                if pd.notnull(total_assets)
                and total_assets > 0
                else np.nan
            )

            # =================================================
            # LONG-TERM DEBT RATIO
            # =================================================

            long_term_debt_ratio = (
                np.nan
            )

            try:

                long_term_debt = (
                    bal_sheet
                    .loc["Long Term Debt"]
                    .iloc[0]
                )

                long_term_debt_ratio = (
                    safe_divide(
                        long_term_debt,
                        total_assets
                    )
                )

            except Exception:

                pass

            # =================================================
            # INTEREST COVERAGE RATIO
            # =================================================

            interest_coverage_ratio = (
                np.nan
            )

            try:

                ebit = (
                    financials
                    .loc["EBIT"]
                    .iloc[0]
                )

                interest_expense = (
                    financials
                    .loc["Interest Expense"]
                    .iloc[0]
                )

                interest_coverage_ratio = (
                    safe_divide(
                        ebit,
                        abs(
                            interest_expense
                        )
                    )
                )

            except Exception:

                pass

            # =================================================
            # FINAL FEATURE RECORD
            # =================================================

            return {

                # Leverage & Capital Structure
                "debt_to_equity":
                    debt_to_equity,

                "long_term_debt_ratio":
                    long_term_debt_ratio,

                "total_debt_to_ebitda":
                    total_debt_to_ebitda,

                # Liquidity
                "quick_ratio":
                    quick_ratio,

                # Profitability
                "operating_margin":
                    operating_margin,

                "net_profit_margin":
                    net_profit_margin,

                "return_on_assets":
                    return_on_assets,

                "revenue_growth_yoy":
                    revenue_growth_yoy,

                # Cash Flow Coverage
                "interest_coverage_ratio":
                    interest_coverage_ratio,

                "ocf_to_total_debt":
                    ocf_to_total_debt,

                "fcf_margin":
                    fcf_margin,

                # Size & Market Risk
                "log_total_assets":
                    log_total_assets,

                "sector":
                    sector,

                "stock_volatility_1y":
                    stock_volatility_1y
            }

        except Exception as e:

            logging.warning(
                f"Failed enrichment for "
                f"{ticker_symbol}: {e}"
            )

            return {}

    # =====================================================
    # TARGET AGGREGATION
    # =====================================================

    def create_rating_buckets(
        self,
        df
    ):

        # rating_bucket_map = {

        #     # High Grade
        #     'AA': 'High_Grade',
        #     'AA-': 'High_Grade',

        #     'A+': 'High_Grade',
        #     'A': 'High_Grade',
        #     'A-': 'High_Grade',

        #     # Medium Grade
        #     'BBB+': 'Medium_Grade',
        #     'BBB': 'Medium_Grade',
        #     'BBB-': 'Medium_Grade',

        #     # Speculative Grade
        #     'BB+': 'Speculative_Grade',
        #     'BB': 'Speculative_Grade',
        #     'BB-': 'Speculative_Grade',

        #     'B+': 'Speculative_Grade',
        #     'B': 'Speculative_Grade',
        #     'B-': 'Speculative_Grade'
        # }

        df["rating_bucket"] = (
            df["credit_rating"]
            .map(RATING_BUCKET_MAP)
        )

        return df

    # =====================================================
    # MAIN ENRICHMENT PIPELINE
    # =====================================================

    def initiate_data_enrichment(self):

        logging.info(
            "Entered data enrichment component"
        )

        try:

            # ============================================
            # LOAD RAW DATA
            # ============================================

            df = pd.read_csv(
                self.enrichment_config
                .raw_data_path
            )

            logging.info(
                f"Dataset loaded with "
                f"shape: {df.shape}"
            )

            # ============================================
            # START ENRICHMENT
            # ============================================

            logging.info(
                "Starting financial "
                "enrichment pipeline"
            )

            enriched_records = []

            for ticker_symbol in tqdm(
                df["ticker"],
                desc="Enriching Companies"
            ):

                record = (
                    self
                    .extract_financial_features(
                        ticker_symbol
                    )
                )

                enriched_records.append(
                    record
                )

                # Avoid Yahoo Finance
                # rate limiting
                time.sleep(0.2)

            # ============================================
            # CREATE ENRICHMENT DATAFRAME
            # ============================================

            enrichment_df = pd.DataFrame(
                enriched_records
            )

            # ============================================
            # MERGE DATASETS
            # ============================================

            df = pd.concat(
                [
                    df.reset_index(
                        drop=True
                    ),

                    enrichment_df.reset_index(
                        drop=True
                    )
                ],
                axis=1
            )

            logging.info(
                "Dataset enrichment completed"
            )

            # ============================================
            # REMOVE MISSING TARGETS
            # ============================================

            df = df.dropna(
                subset=["credit_rating"]
            )

            # ============================================
            # TARGET AGGREGATION
            # ============================================

            df = self.create_rating_buckets(
                df
            )

            logging.info(
                f"Bucket distribution:\n"
                f"{df['rating_bucket'].value_counts()}"
            )
            
            # ============================================
            # REMOVE UNMAPPED TARGETS
            # ============================================

            df = df.dropna(
                subset=["rating_bucket"]
            )

            logging.info(
                "Rating bucket aggregation "
                "completed"
            )

            # ============================================
            # SAVE ENRICHED DATASET
            # ============================================

            df.to_csv(
                self.enrichment_config
                .enriched_data_path,
                index=False
            )

            logging.info(
                "Enriched dataset saved"
            )

            # ============================================
            # TRAIN / TEST SPLIT
            # ============================================

            train_df, test_df = (
                train_test_split(

                    df,

                    test_size=0.2,

                    random_state=42,

                    stratify=df[
                        "rating_bucket"
                    ]
                )
            )

            logging.info(
                "Train-test split completed"
            )

            # ============================================
            # SAVE TRAIN DATA
            # ============================================

            train_df.to_csv(

                self.enrichment_config
                .train_data_path,

                index=False
            )

            # ============================================
            # SAVE TEST DATA
            # ============================================

            test_df.to_csv(

                self.enrichment_config
                .test_data_path,

                index=False
            )

            logging.info(
                "Train and test datasets saved"
            )

            return (

                self.enrichment_config
                .train_data_path,

                self.enrichment_config
                .test_data_path
            )

        except Exception as e:

            raise CustomException(
                e,
                sys
            )


if __name__ == "__main__":

    obj = DataEnrichment()

    train_path, test_path = (
        obj.initiate_data_enrichment()
    )

    print(train_path)
    print(test_path)