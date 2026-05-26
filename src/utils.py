import os
import sys
import pickle
import json

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)

from sklearn.utils.class_weight import compute_sample_weight

from src.exception import CustomException
from src.logger import logging
from src.config.rating_buckets import ARTIFACT_DIR

import pandas as pd
import numpy as np

import optuna
# =====================================================
# SAFE DIVISION
# =====================================================

def safe_divide(
    numerator,
    denominator
):
    """
    Safely divides two values.

    Returns NaN if:
    - values are missing
    - denominator is zero
    """

    if (
        pd.notnull(numerator)
        and pd.notnull(denominator)
        and denominator != 0
    ):

        return numerator / denominator

    return np.nan


# =====================================================
# STOCK VOLATILITY
# =====================================================

def calculate_stock_volatility(
    ticker_obj
):
    """
    Calculates annualized 1-year
    stock return volatility.
    """

    try:

        hist = ticker_obj.history(
            period="1y"
        )

        if (
            hist.empty
            or len(hist) < 30
        ):

            return np.nan

        returns = (
            hist["Close"]
            .pct_change()
            .dropna()
        )

        annualized_volatility = (
            returns.std()
            * np.sqrt(252)
        )

        return annualized_volatility

    except Exception:

        return np.nan


# =====================================================
# SAVE OBJECT
# =====================================================

def save_object(
    file_path,
    obj
):
    """
    Saves Python objects such as:
    - preprocessors
    - encoders
    - trained models
    - pipeline artifacts
    """

    try:

        dir_path = os.path.dirname(
            file_path
        )

        os.makedirs(
            dir_path,
            exist_ok=True
        )

        with open(
            file_path,
            "wb"
        ) as file_obj:

            pickle.dump(
                obj,
                file_obj
            )

        logging.info(
            f"Object saved successfully "
            f"at: {file_path}"
        )

    except Exception as e:

        raise CustomException(
            e,
            sys
        )


def load_object(file_path):
    """Load a pickled artifact (model, preprocessor, encoder, etc.)."""

    try:
        with open(file_path, "rb") as file_obj:
            obj = pickle.load(file_obj)

        logging.info(f"Object loaded successfully from: {file_path}")
        return obj

    except Exception as e:
        raise CustomException(e, sys)


# =====================================================
# MODELS EVALUATION
# =====================================================

def evaluate_models(
    X_train,
    y_train, 
    models,
    cv=5,
    scoring_metric="f1_macro"
):
    """
    Evaluate multiple models using Stratified K-Fold
    cross-validation.
    """
    try:
        
        logging.info("Starting baseline model evaluation...")
        
        cv = StratifiedKFold(
            n_splits=cv,
            shuffle=True,
            random_state=42
        )

        model_report = {}

        for model_name, model in models.items():

            logging.info(f"Evaluating {model_name}...")

            scores = cross_val_score(
                model,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring_metric
            )

            mean_score = scores.mean()

            model_report[model_name] = mean_score

            logging.info(f"{model_name} - Mean {scoring_metric}: {mean_score}")

        logging.info("Baseline model evaluation completed successfully")

        return model_report

    except Exception as e:
        raise CustomException(e, sys)

# =====================================================
# CALCULATE PR-AUC
# =====================================================

def calculate_pr_auc(
    y_true,
    y_probs,
    classes
):
    """
    Calculate MulticlassPR-AUC score.
    """
    try:
        y_true_bin = label_binarize(y_true, classes=classes)

        pr_auc = average_precision_score(
            y_true_bin,
            y_probs,
            average="macro"
        )
    
        return pr_auc

    except Exception as e:
        raise CustomException(e, sys)

# =====================================================
# CALCULATE CLASSIFICATION METRICS
# =====================================================

def calculate_classification_metrics(
    y_true,
    y_pred,
):
    """
    Calculate classification metrics.
    """
    try:
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        }
        return metrics

    except Exception as e:
        raise CustomException(e, sys)

# =====================================================
# GENERIC OPTUNA HYPERPARAMETER TUNER
# =====================================================

# Ensure optuna logs don't flood your console during execution sweeps
optuna.logging.set_verbosity(optuna.logging.WARNING)

def tune_model(
    model_class,
    search_space,
    X_train,
    y_train,
    scoring_metric="f1_macro", # Can be a string alias OR a custom scikit-learn Scorer object
    n_trials=30,
    cv=5,
    fixed_params=None
):
    """
    Generic Optuna hyperparameter tuner compatible with basic string metrics
    and custom multi-class probability metrics alike.
    """
    try:
        logging.info(f"Starting Optuna tuning for {model_class.__name__}...")

        fixed_params = fixed_params or {}
        
        # Enforce Stratified splitting to protect your rare rating classes across slices
        cv_strategy = StratifiedKFold(
            n_splits=cv,
            shuffle=True,
            random_state=42
        )

        # ============================================
        # OPTUNA OBJECTIVE
        # ============================================
        def objective(trial):
            params = {}

            for param_name, config in search_space.items():
                if config["type"] == "int":
                    params[param_name] = trial.suggest_int(
                        param_name, config["min"], config["max"]
                    )
                elif config["type"] == "float":
                    params[param_name] = trial.suggest_float(
                        param_name, 
                        config["min"], 
                        config["max"], 
                        log=config.get("log", False)
                    )
                elif config["type"] == "categorical":
                    params[param_name] = trial.suggest_categorical(
                        param_name, config["choices"]
                    )

            # Merge fixed parameters (like auto_class_weights or random states)
            params.update(fixed_params)

            model = model_class(**params)

            # Calculate validation splits across the requested metric engine
            scores = cross_val_score(
                model,
                X_train,
                y_train,
                cv=cv_strategy,
                scoring=scoring_metric,
                error_score="raise" # Force immediate failure if a fold crashes so you catch issues instantly
            )

            return float(np.mean(scores))

        # ============================================
        # CREATE OPTUNA STUDY
        # ============================================
        study = optuna.create_study(
            direction="maximize",
            study_name=model_class.__name__,
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        study.optimize(objective, n_trials=n_trials)

        logging.info(f"Tuning complete for {model_class.__name__}. Best Score: {study.best_value}")
        return study.best_params

    except Exception as e:
        raise CustomException(e, sys)

# =====================================================
# SAVE METRICS
# =====================================================

def save_metrics(
    file_path,
    metrics
):
    """
    Save evaluation metrics as JSON.
    """

    try:

        logging.info(f"Saving metrics to {file_path}...")

        dir_path = os.path.dirname(file_path)

        os.makedirs(
            dir_path,
            exist_ok=True
        )

        with open(file_path, "w") as json_file:
            json.dump(metrics, json_file, indent=4)

        logging.info(
            f"Metrics saved successfully at: {file_path}"
        )

    except Exception as e:

        raise CustomException(e, sys)

# =====================================================
# SAVE CONFUSION MATRIX
# =====================================================

def save_confusion_matrix(
    y_true,
    y_pred,
    labels,
    file_path
):
    """
    Save confusion matrix as CSV.
    """

    try:

        logging.info(f"Saving confusion matrix to {file_path}...")

        cm = confusion_matrix(y_true=y_true, y_pred=y_pred, labels=labels)

        cm_df = pd.DataFrame(cm, index=labels, columns=labels)

        dir_path = os.path.dirname(file_path)

        os.makedirs(dir_path, exist_ok=True)

        cm_df.to_csv(file_path, index=False)

        logging.info(
            f"Confusion matrix saved successfully at: {file_path}"
        )

    except Exception as e:

        raise CustomException(e, sys)

# =====================================================
# SAVE FEATURE IMPORTANCE
# =====================================================

def save_feature_importance(
    model,
    feature_names,
    file_path
):
    """
    Save feature importance scores as CSV.
    """

    try:

        logging.info(f"Saving feature importance to {file_path}...")

        # Check if model supports feature importance
        if not hasattr(model, "feature_importances_"):

            logging.warning(
                "Model does not support feature importance."
            )

            return

        importance_df = pd.DataFrame(
            data={
                "feature": feature_names,
                "importance": model.feature_importances_
            }
        )

        importance_df = importance_df.sort_values(
            by="importance",
            ascending=False
        )

        dir_path = os.path.dirname(file_path)

        os.makedirs(dir_path, exist_ok=True)

        importance_df.to_csv(file_path, index=False)

        logging.info(
            f"Feature importance saved successfully at: {file_path}"
        )

    except Exception as e:

        raise CustomException(e, sys)

# =====================================================
# TRAIN, EVALUATE AND SELECT BEST MODEL
# =====================================================

def train_and_select_best_model(
    top_models,
    model_configs,
    X_train,
    y_train,
    X_test,
    y_test,
    feature_names,
    cv=5,
    n_trials=30,
    scoring_metric="f1_macro",
):
    """
    Tunes, trains, evaluate and select the best model from top-performing baseline candidates.
    """
    try:
        logging.info("Starting final model training and selection")

        # final model tracking 
        best_model = None
        best_model_name = None
        best_macro_f1 = -np.inf
        final_results = {}

        # Model loop
        for model_name, _ in top_models:
            logging.info(f"Processing {model_name}...")

            # load model configuration
            config = model_configs[model_name]
            model_class = config["model_class"]
            search_space = config["search_space"]
            fixed_params = config["fixed_params"]

            # Hyperparameter tuning
            if search_space is not None:

                logging.info(f"Starting hyperparameter tuning for {model_name}...")

                best_params = tune_model(
                    model_class=model_class,
                    search_space=search_space,
                    X_train=X_train,
                    y_train=y_train,
                    scoring_metric=scoring_metric,
                    n_trials=n_trials,
                    cv=cv,
                    fixed_params=fixed_params
                )
                logging.info(f"Best parameters for {model_name}: {best_params}")
            
            else:
                logging.info(f"No hyperparameter tuning for {model_name}")
                best_params = {}

            # Merge fixed and tuned parameters
            best_params.update(fixed_params)

            # Train the final model
            logging.info(f"Training final {model_name} with parameters: {best_params}")

            model = model_class(**best_params)

            # XGBoost sample balancing
            if model_name == "XGBoost":
                sample_weights = compute_sample_weight(
                    class_weight="balanced",
                    y=y_train
                )
                model.fit(X_train, y_train, sample_weight=sample_weights)
            else:
                model.fit(X_train, y_train)
            logging.info(f"Final {model_name} trained successfully")

            # Evaluate the final model
            logging.info(f"Evaluating final {model_name}...")

            y_pred = model.predict(X_test)
            y_probs = model.predict_proba(X_test)

            # Classification metrics
            metrics = calculate_classification_metrics(y_test, y_pred)
            logging.info(f"Classification metrics for {model_name}: {metrics}")

            # PR-AUC
            pr_auc = calculate_pr_auc(y_test, y_probs, classes=np.unique(y_train))

            metrics["pr_auc"] = pr_auc

            final_results[model_name] = {
                "best_params": best_params,
                "metrics":metrics
            }

            logging.info(f"{model_name} - Final metrics: {metrics}")

            # Save confusion matrix
            save_confusion_matrix(
                y_true=y_test,
                y_pred=y_pred,
                labels=sorted(np.unique(y_test)),
                file_path=(
                    os.path.join(ARTIFACT_DIR, "confusion_matrices", f"{model_name.lower().replace(' ', '_')}_confusion_matrix.csv")
                )
            )

            # Save feature importance
            save_feature_importance(
                model=model,
                feature_names=feature_names,
                file_path=(
                    os.path.join(ARTIFACT_DIR, "feature_importances", f"{model_name.lower().replace(' ', '_')}_feature_importance.csv")
                )
            )

            # Best model tracking
            if metrics["macro_f1"] > best_macro_f1:
                best_macro_f1 = metrics["macro_f1"]
                best_model = model
                best_model_name = model_name

        # save final metrics
        save_metrics(
            file_path =os.path.join(ARTIFACT_DIR, "final_metrics.json"),
            metrics=final_results
        )
        # Final Logging
        logging.info(f"Best model selected: {best_model_name} with macro F1: {best_macro_f1}")

        return(
            best_model,
            best_model_name,
            final_results,
        )    
            
    except Exception as e:
        raise CustomException(e, sys)

