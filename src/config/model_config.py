from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from src.config.rating_buckets import BUCKET_VERSION

# =====================================================
# 4-BUCKET MODEL CONFIGURATION
# =====================================================

MODEL_CONFIGS_4_BUCKET = {
    # =====================================================
    # LOGISTIC REGRESSION
    # =====================================================

    "Logistic Regression": {

        "model_class": LogisticRegression,

        "baseline_model": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

        "fixed_params": {
            "max_iter": 1000,
            "class_weight": "balanced",
            "random_state": 42
        },

        "search_space": None
    },

    # =====================================================
    # RANDOM FOREST
    # =====================================================

    "Random Forest": {

        "model_class": RandomForestClassifier,

        "baseline_model": RandomForestClassifier(
            class_weight="balanced",
            random_state=42
        ),

        "fixed_params": {
            "class_weight": "balanced",
            "random_state": 42
        },

        "search_space": {
            "n_estimators": {
                "type": "int",
                "min": 100,
                "max": 1000,
            },
            "max_depth": {
                "type": "int",
                "min": 3,
                "max": 20,
            },
            "min_samples_split": {
                "type": "int",
                "min": 2,
                "max": 15,
            },
            "min_samples_leaf": {
                "type": "int",
                "min": 1,
                "max": 10,
            },
            "max_features": {
                "type": "categorical",
                "choices": ["sqrt", "log2", None],
            },
            "bootstrap": {
                "type": "categorical",
                "choices": [True],
            },

            "class_weight": {
                "type": "categorical",
                "choices": ["balanced", "balanced_subsample"],
            },

        }
   
    },

    # =====================================================
    # XGBOOST
    # =====================================================

    "XGBoost": {

        "model_class": XGBClassifier,

        "baseline_model": XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42
        ),


        "fixed_params": {
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "random_state": 42
        },

        "search_space": {
            "n_estimators": {
                "type": "int",
                "min": 100,
                "max": 800,
            },
            "max_depth": {
                "type": "int",
                "min": 3,
                "max": 8,
            },
            "learning_rate": {
                "type": "float",
                "min": 0.01,
                "max": 0.3,
                "log": True,
            },
            "subsample": {
                "type": "float",
                "min": 0.6,
                "max": 1.0,
            },
            "colsample_bytree": {
                "type": "float",
                "min": 0.6,
                "max": 1.0,
            },
            "min_child_weight": {
                "type": "float",
                "min": 1,
                "max": 10,
            },
            "gamma": {
                "type": "float",
                "min": 0.0,
                "max": 5.0,
            },
            "reg_alpha": {
                "type": "float",
                "min": 1e-3,
                "max": 10,
                "log": True,
            },

            "reg_lambda": {
                "type": "float",
                "min": 1e-3,
                "max": 10,
                "log": True,
            },
        },
        
    },

    # =====================================================
    # CATBOOST
    # =====================================================

    "CatBoost": {
        "model_class": CatBoostClassifier,

        "baseline_model": CatBoostClassifier(
            objective="MultiClass",
            auto_class_weights="Balanced",
            verbose=0, 
            random_state=42
        ),


        "fixed_params": {
            "objective": "MultiClass",
            "auto_class_weights": "Balanced",
            "verbose": 0,
            "random_state": 42
        },

        "search_space": {
            "iterations": {
                "type": "int",
                "min": 400,     # 400
                "max": 700,    # 700
            },
            "depth": {
                "type": "int",
                "min": 9,
                "max": 11,
            },
            "learning_rate": {
                "type": "float",
                "min": 0.04, # 0.04
                "max": 0.10, # 0.10
                "log": True,
            },
            "l2_leaf_reg": {
                "type": "float",
                "min": 1.0,
                "max": 10.0, # 10.0
            },
            "bagging_temperature": {
                "type": "float",
                "min": 0.0, # 0.0
                "max": 5.0, #5.0
            },
            "border_count": {
                "type": "int",
                "min": 32,  # 32
                "max": 255,
            }
        },

    }
}
# =====================================================
# 3-BUCKET MODEL CONFIGURATION
# =====================================================
# MODEL_CONFIGS_3_BUCKET = {
#     # =====================================================
#     # LOGISTIC REGRESSION
#     # =====================================================

#     "Logistic Regression": {

#         "model_class": LogisticRegression,

#         "baseline_model": LogisticRegression(
#             max_iter=1000,
#             class_weight="balanced",
#             random_state=42
#         ),

#         "fixed_params": {
#             "max_iter": 1000,
#             "class_weight": "balanced",
#             "random_state": 42
#         },

#         "search_space": None
#     },

#     # =====================================================
#     # RANDOM FOREST
#     # =====================================================

#     "Random Forest": {

#         "model_class": RandomForestClassifier,

#         "baseline_model": RandomForestClassifier(
#             class_weight="balanced",
#             random_state=42
#         ),

#         "fixed_params": {
#             "class_weight": "balanced",
#             "random_state": 42
#         },

#         "search_space": {
#             "n_estimators": {
#                 "type": "int",
#                 "min": 100,
#                 "max": 1000,
#             },
#             "max_depth": {
#                 "type": "int",
#                 "min": 3,
#                 "max": 20,
#             },
#             "min_samples_split": {
#                 "type": "int",
#                 "min": 2,
#                 "max": 15,
#             },
#             "min_samples_leaf": {
#                 "type": "int",
#                 "min": 1,
#                 "max": 10,
#             },
#             "max_features": {
#                 "type": "categorical",
#                 "choices": ["sqrt", "log2", None],
#             },
#             "bootstrap": {
#                 "type": "categorical",
#                 "choices": [True],
#             },

#             "class_weight": {
#                 "type": "categorical",
#                 "choices": ["balanced", "balanced_subsample"],
#             },

#         }
   
#     },

#     # =====================================================
#     # XGBOOST
#     # =====================================================

#     "XGBoost": {

#         "model_class": XGBClassifier,

#         "baseline_model": XGBClassifier(
#             objective="multi:softprob",
#             eval_metric="mlogloss",
#             random_state=42
#         ),


#         "fixed_params": {
#             "objective": "multi:softprob",
#             "eval_metric": "mlogloss",
#             "random_state": 42
#         },

#         "search_space": {
#             "n_estimators": {
#                 "type": "int",
#                 "min": 100,
#                 "max": 800,
#             },
#             "max_depth": {
#                 "type": "int",
#                 "min": 3,
#                 "max": 8,
#             },
#             "learning_rate": {
#                 "type": "float",
#                 "min": 0.01,
#                 "max": 0.3,
#                 "log": True,
#             },
#             "subsample": {
#                 "type": "float",
#                 "min": 0.6,
#                 "max": 1.0,
#             },
#             "colsample_bytree": {
#                 "type": "float",
#                 "min": 0.6,
#                 "max": 1.0,
#             },
#             "min_child_weight": {
#                 "type": "float",
#                 "min": 1,
#                 "max": 10,
#             },
#             "gamma": {
#                 "type": "float",
#                 "min": 0.0,
#                 "max": 5.0,
#             },
#             "reg_alpha": {
#                 "type": "float",
#                 "min": 1e-3,
#                 "max": 10,
#                 "log": True,
#             },

#             "reg_lambda": {
#                 "type": "float",
#                 "min": 1e-3,
#                 "max": 10,
#                 "log": True,
#             },
#         },
        
#     },

#     # =====================================================
#     # CATBOOST
#     # =====================================================

#     # "CatBoost": {
#     #     "model_class": CatBoostClassifier,

#     #     "baseline_model": CatBoostClassifier(
#     #         objective="MultiClass",
#     #         auto_class_weights="Balanced",
#     #         verbose=0, 
#     #         random_state=42
#     #     ),


#     #     "fixed_params": {
#     #         "objective": "MultiClass",
#     #         "auto_class_weights": "Balanced",
#     #         "verbose": 0,
#     #         "random_state": 42
#     #     },

#     #     "search_space": {
#     #         "iterations": {
#     #             "type": "int",
#     #             "min": 400,     # 400
#     #             "max": 700,    # 700
#     #         },
#     #         "depth": {
#     #             "type": "int",
#     #             "min": 9,
#     #             "max": 11,
#     #         },
#     #         "learning_rate": {
#     #             "type": "float",
#     #             "min": 0.04, # 0.04
#     #             "max": 0.10, # 0.10
#     #             "log": True,
#     #         },
#     #         "l2_leaf_reg": {
#     #             "type": "float",
#     #             "min": 1.0,
#     #             "max": 10.0, # 10.0
#     #         },
#     #         "bagging_temperature": {
#     #             "type": "float",
#     #             "min": 0.0, # 0.0
#     #             "max": 5.0, #5.0
#     #         },
#     #         "border_count": {
#     #             "type": "int",
#     #             "min": 32,  # 32
#     #             "max": 255,
#     #         }
#     #     },

#     # }

#     # =====================================================
#     # CATBOOST (Narrowed to reproduce near-identical results)
#     # =====================================================

#     "CatBoost": {
#         "model_class": CatBoostClassifier,

#         "baseline_model": CatBoostClassifier(
#             objective="MultiClass",
#             auto_class_weights="Balanced",
#             verbose=0, 
#             random_state=42
#         ),

#         "fixed_params": {
#             "objective": "MultiClass",
#             "auto_class_weights": "Balanced",
#             "verbose": 0,
#             "random_state": 42
#         },

#         "search_space": {
#             # Locked to the exact integer found
#             "iterations": {
#                 "type": "int",
#                 "min": 493,     
#                 "max": 493,    
#             },
#             # Locked to the exact integer found
#             "depth": {
#                 "type": "int",
#                 "min": 10,
#                 "max": 10,
#             },
#             # Narrowed float window around 0.05966
#             "learning_rate": {
#                 "type": "float",
#                 "min": 0.059, 
#                 "max": 0.060, 
#                 "log": False, # Changed to False since the range is tiny now
#             },
#             # Narrowed float window around 1.3333
#             "l2_leaf_reg": {
#                 "type": "float",
#                 "min": 1.33,
#                 "max": 1.34, 
#             },
#             # Narrowed float window around 3.2371
#             "bagging_temperature": {
#                 "type": "float",
#                 "min": 3.23, 
#                 "max": 3.24, 
#             },
#             # Locked to the exact integer found
#             "border_count": {
#                 "type": "int",
#                 "min": 109,  
#                 "max": 109,
#             }
#         },
#     }
# }

MODEL_CONFIGS_3_BUCKET = {
    # =====================================================
    # LOGISTIC REGRESSION
    # =====================================================
    "Logistic Regression": {
        "model_class": LogisticRegression,
        "baseline_model": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),
        "fixed_params": {
            "max_iter": 1000,
            "class_weight": "balanced",
            "random_state": 42
        },
        "search_space": None
    },

    # =====================================================
    # RANDOM FOREST
    # =====================================================
    "Random Forest": {
        "model_class": RandomForestClassifier,
        "baseline_model": RandomForestClassifier(
            class_weight="balanced",
            random_state=42
        ),
        "fixed_params": {
            "class_weight": "balanced",
            "random_state": 42
        },
        "search_space": {
            "n_estimators": {"type": "int", "min": 100, "max": 1000},
            "max_depth": {"type": "int", "min": 3, "max": 20},
            "min_samples_split": {"type": "int", "min": 2, "max": 15},
            "min_samples_leaf": {"type": "int", "min": 1, "max": 10},
            "max_features": {"type": "categorical", "choices": ["sqrt", "log2", None]},
            "bootstrap": {"type": "categorical", "choices": [True]},
            "class_weight": {"type": "categorical", "choices": ["balanced", "balanced_subsample"]},
        }
    },

    # =====================================================
    # XGBOOST
    # =====================================================
    "XGBoost": {
        "model_class": XGBClassifier,
        "baseline_model": XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42
        ),
        "fixed_params": {
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "random_state": 42
        },
        "search_space": {
            "n_estimators": {"type": "int", "min": 100, "max": 800},
            "max_depth": {"type": "int", "min": 3, "max": 8},
            "learning_rate": {"type": "float", "min": 0.01, "max": 0.3, "log": True},
            "subsample": {"type": "float", "min": 0.6, "max": 1.0},
            "colsample_bytree": {"type": "float", "min": 0.6, "max": 1.0},
            "min_child_weight": {"type": "float", "min": 1, "max": 10},
            "gamma": {"type": "float", "min": 0.0, "max": 5.0},
            "reg_alpha": {"type": "float", "min": 1e-3, "max": 10, "log": True},
            "reg_lambda": {"type": "float", "min": 1e-3, "max": 10, "log": True},
        },
    },

    # =====================================================
    # CATBOOST (Optimized Strategy for Small Datasets)
    # =====================================================
    # "CatBoost": {
    #     "model_class": CatBoostClassifier,
    #     "baseline_model": CatBoostClassifier(
    #         objective="MultiClass",
    #         auto_class_weights="Balanced",
    #         verbose=0, 
    #         random_state=42
    #     ),
    #     "fixed_params": {
    #         "objective": "MultiClass",
    #         "auto_class_weights": "Balanced",
    #         "verbose": 0,
    #         "random_state": 42
    #     },
    #     "search_space": {
    #         # Fewer trees prevent a small dataset from getting overfit early on
    #         "iterations": {
    #             "type": "int",
    #             "min": 200,     
    #             "max": 600,    
    #         },
    #         # CRITICAL CHANGE: Shifting depth down from (9-11) to (4-8).
    #         # Shallow trees are vastly superior for preventing overfitting on tiny dimensions.
    #         "depth": {
    #             "type": "int",
    #             "min": 4,
    #             "max": 8,
    #         },
    #         "learning_rate": {
    #             "type": "float",
    #             "min": 0.01, 
    #             "max": 0.20, 
    #             "log": True, 
    #         },
    #         # Higher regularization range helps smooth out noisy splits
    #         "l2_leaf_reg": {
    #             "type": "float",
    #             "min": 1.0,
    #             "max": 15.0, 
    #         },
    #         # Allows Bayesian bootstrap to run smoothly across samples
    #         "bagging_temperature": {
    #             "type": "float",
    #             "min": 0.0, 
    #             "max": 3.0, 
    #         },
    #         "border_count": {
    #             "type": "int",
    #             "min": 32,  
    #             "max": 255,
    #         }
    #     },
    # }

    "CatBoost": {
    "model_class": CatBoostClassifier,

    "baseline_model": CatBoostClassifier(
        objective="MultiClass",
        auto_class_weights="Balanced",
        verbose=0,
        random_state=42
    ),

    "fixed_params": {
        "objective": "MultiClass",
        "auto_class_weights": "Balanced",
        "verbose": 0,
        "random_state": 42
    },

    "search_space": {

        "iterations": {
            "type": "int",
            "min": 363,
            "max": 363,
        },

        "depth": {
            "type": "int",
            "min": 3,
            "max": 3,
        },

        "learning_rate": {
            "type": "float",
            "min": 0.05492823843431172,
            "max": 0.05492823843431172,
        },

        "l2_leaf_reg": {
            "type": "float",
            "min": 2.8586374161151213,
            "max": 2.8586374161151213,
        },

        "bagging_temperature": {
            "type": "float",
            "min": 4.872023970239991,
            "max": 4.872023970239991,
        },

        "border_count": {
            "type": "int",
            "min": 234,
            "max": 234,
        }
    },
}
}

# =====================================================
# MODEL CONFIGURATION REGISTRY
# =====================================================

MODEL_CONFIGS = MODEL_CONFIGS_4_BUCKET if BUCKET_VERSION == 4 else MODEL_CONFIGS_3_BUCKET