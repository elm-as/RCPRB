"""Recession probability models: base rate, probit on the term spread or financial features, logit, LightGBM."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.rcprb_config import FEATURES, FINANCIAL_FEATURES, MODEL_NAMES, RcprbModelConfig


def fit_probit_probabilities(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, pd.Series]:
    """Maximum-likelihood probit with intercept; returns test probabilities and the fitted coefficients."""
    model = sm.Probit(train["target"], sm.add_constant(train[columns], has_constant="add")).fit(disp=0, maxiter=200)
    probabilities = model.predict(sm.add_constant(test[columns], has_constant="add"))
    return np.asarray(probabilities), model.params


def fit_logit_probabilities(train: pd.DataFrame, test: pd.DataFrame, config: RcprbModelConfig) -> np.ndarray:
    """L2-penalized logistic regression on standardized features (scaler fitted on training rows only)."""
    model = make_pipeline(StandardScaler(), LogisticRegression(C=config.logit_c, max_iter=2000))
    model.fit(train[list(FEATURES)], train["target"])
    return model.predict_proba(test[list(FEATURES)])[:, 1]


def fit_lgbm_probabilities(train: pd.DataFrame, test: pd.DataFrame, config: RcprbModelConfig) -> tuple[np.ndarray, np.ndarray]:
    """Shallow gradient-boosted trees; returns test probabilities and split-gain importances."""
    model = lgb.LGBMClassifier(
        n_estimators=config.lgbm_rounds,
        learning_rate=config.lgbm_learning_rate,
        num_leaves=config.lgbm_num_leaves,
        min_child_samples=config.lgbm_min_child_samples,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=config.seed,
        verbose=-1,
    ).fit(train[list(FEATURES)], train["target"])
    return model.predict_proba(test[list(FEATURES)])[:, 1], model.booster_.feature_importance("gain")


def predict_recession_block(train: pd.DataFrame, test: pd.DataFrame, config: RcprbModelConfig) -> tuple[pd.DataFrame, dict]:
    """Probabilities of every model for one block of origins, with the term-spread slope and LightGBM gains."""
    out = pd.DataFrame(index=test.index)
    out[MODEL_NAMES[0]] = float(train["target"].mean())
    out[MODEL_NAMES[1]], params = fit_probit_probabilities(train, test, ["term_spread"])
    out[MODEL_NAMES[2]], _ = fit_probit_probabilities(train, test, list(FINANCIAL_FEATURES))
    out[MODEL_NAMES[3]] = fit_logit_probabilities(train, test, config)
    out[MODEL_NAMES[4]], gains = fit_lgbm_probabilities(train, test, config)
    return out, {"term_slope": float(params["term_spread"]), "gains": gains}
