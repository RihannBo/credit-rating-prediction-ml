import numpy as np
import pandas as pd

from sklearn.base import (
    BaseEstimator,
    TransformerMixin
)


# =====================================================
# INTERNAL HELPER
# =====================================================

def to_dataframe(X):
    """
    Ensures transformer compatibility
    with both NumPy arrays and
    Pandas DataFrames.
    """

    if isinstance(X, pd.DataFrame):

        return X

    return pd.DataFrame(X)


def _passthrough_feature_names(input_features):
    """Return input feature names unchanged (passthrough transformers)."""
    if input_features is None:
        raise ValueError("input_features is required")
    return np.asarray(input_features, dtype=object)


# =====================================================
# GROUP-WISE MEDIAN IMPUTER
# =====================================================

class IndexMedianImputer(
    BaseEstimator,
    TransformerMixin
):
    """
    Imputes missing numerical values
    using the median within each
    index group (e.g. DAX, MDAX).

    Falls back to global median
    if the group median is unavailable.
    """

    def __init__(
        self,
        numeric_features,
        index_column="index"
    ):

        self.numeric_features = (
            numeric_features
        )

        self.index_column = (
            index_column
        )

    # ============================================
    # FIT
    # ============================================

    def fit(
        self,
        X,
        y=None
    ):

        X_df = to_dataframe(X)

        self.global_medians_ = (
            X_df[
                self.numeric_features
            ].median()
        )

        self.index_medians_ = (
            X_df
            .groupby(self.index_column)[
                self.numeric_features
            ]
            .median()
        )

        return self

    # ============================================
    # TRANSFORM
    # ============================================

    def transform(
        self,
        X
    ):

        X_df = (
            to_dataframe(X)
            .copy()
        )

        for col in self.numeric_features:

            group_medians = (
                X_df[
                    self.index_column
                ].map(
                    self.index_medians_[col]
                )
            )

            X_df[col] = (

                X_df[col]

                .fillna(group_medians)

                .fillna(
                    self.global_medians_[col]
                )
            )

        return X_df

    def get_feature_names_out(self, input_features=None):
        return _passthrough_feature_names(input_features)


# =====================================================
# WINSORIZER
# =====================================================

class Winsorizer(
    BaseEstimator,
    TransformerMixin
):
    """
    Clips numerical feature values
    using training-set quantile bounds.
    """

    def __init__(
        self,
        numeric_features,
        lower_quantile=0.01,
        upper_quantile=0.99
    ):

        self.numeric_features = (
            numeric_features
        )

        self.lower_quantile = (
            lower_quantile
        )

        self.upper_quantile = (
            upper_quantile
        )

    # ============================================
    # FIT
    # ============================================

    def fit(
        self,
        X,
        y=None
    ):

        X_df = to_dataframe(X)

        self.bounds_ = {}

        for col in self.numeric_features:

            if col not in X_df.columns:

                continue

            lower_bound = (
                X_df[col]
                .quantile(
                    self.lower_quantile
                )
            )

            upper_bound = (
                X_df[col]
                .quantile(
                    self.upper_quantile
                )
            )

            self.bounds_[col] = (
                lower_bound,
                upper_bound
            )

        return self

    # ============================================
    # TRANSFORM
    # ============================================

    def transform(
        self,
        X
    ):

        X_df = (
            to_dataframe(X)
            .copy()
        )

        for col, (
            lower_bound,
            upper_bound

        ) in self.bounds_.items():

            if col in X_df.columns:

                X_df[col] = (
                    X_df[col]
                    .clip(
                        lower_bound,
                        upper_bound
                    )
                )

        return X_df

    def get_feature_names_out(self, input_features=None):
        return _passthrough_feature_names(input_features)


# =====================================================
# DROP COLUMNS TRANSFORMER
# =====================================================

class DropColumnsTransformer(
    BaseEstimator,
    TransformerMixin
):
    """
    Drops helper columns that are
    no longer needed inside the
    preprocessing pipeline.
    """

    def __init__(
        self,
        columns_to_drop
    ):

        self.columns_to_drop = (
            columns_to_drop
        )

    # ============================================
    # FIT
    # ============================================

    def fit(
        self,
        X,
        y=None
    ):

        return self

    # ============================================
    # TRANSFORM
    # ============================================

    def transform(
        self,
        X
    ):

        X_df = to_dataframe(X)

        return X_df.drop(
            columns=self.columns_to_drop,
            errors="ignore"
        )

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            raise ValueError("input_features is required")
        input_features = np.asarray(input_features, dtype=object)
        return np.array(
            [name for name in input_features if name not in self.columns_to_drop],
            dtype=object,
        )