"""
ml_pipeline.py
──────────────
Machine-learning pipeline for pandemic prediction.

• Prepares features from simulation dataset
• Trains two Keras ANNs:
    – Regression  : predict peak infection count
    – Classification: predict binary outbreak (0/1)
• Evaluates both models
• Computes permutation feature importance (fast, model-agnostic)
• Optional SHAP analysis via KernelExplainer
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ─── Constants ────────────────────────────────────────────────────────────────

MOBILITY_ENC: dict[str, int] = {"Low": 0, "Medium": 1, "High": 2}

RAW_FEATURES = [
    "population",
    "infection_rate",
    "recovery_rate",
    "mobility_encoded",
    "initial_infected",
]
FEATURE_LABELS = [
    "Population Size",
    "Infection Rate",
    "Recovery Rate",
    "Mobility Level",
    "Initial Infected",
]


# ─── Feature Engineering ─────────────────────────────────────────────────────

def prepare_features(df: pd.DataFrame) -> np.ndarray:
    """Encode mobility and return feature matrix X."""
    df = df.copy()
    df["mobility_encoded"] = df["mobility"].map(MOBILITY_ENC).fillna(1)
    return df[RAW_FEATURES].values.astype(float)


# ─── Model Builders ──────────────────────────────────────────────────────────

def _dense_block(units: int, dropout: float = 0.2):
    return [
        layers.Dense(units, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(dropout),
    ]


def build_regression_model(input_dim: int) -> keras.Model:
    """Feedforward ANN for peak-infection-count regression."""
    model = keras.Sequential(
        [layers.Input(shape=(input_dim,))]
        + _dense_block(128, 0.3)
        + _dense_block(64, 0.2)
        + _dense_block(32, 0.1)
        + [layers.Dense(1, activation="linear")],
        name="regression_ann",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_classification_model(input_dim: int) -> keras.Model:
    """Feedforward ANN for binary outbreak classification."""
    model = keras.Sequential(
        [layers.Input(shape=(input_dim,))]
        + _dense_block(128, 0.3)
        + _dense_block(64, 0.2)
        + _dense_block(32, 0.1)
        + [layers.Dense(1, activation="sigmoid")],
        name="classification_ann",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ─── Streamlit Progress Callback ─────────────────────────────────────────────

class StreamlitProgressCallback(keras.callbacks.Callback):
    """Push epoch-level training progress to a Streamlit progress bar."""

    def __init__(self, total_epochs: int, progress_fn, offset: float = 0.0, scale: float = 1.0):
        super().__init__()
        self.total_epochs = total_epochs
        self.progress_fn = progress_fn
        self.offset = offset
        self.scale = scale

    def on_epoch_end(self, epoch, logs=None):
        pct = self.offset + self.scale * (epoch + 1) / self.total_epochs
        self.progress_fn(min(pct, 1.0))


# ─── Training Pipeline ───────────────────────────────────────────────────────

def train_pipeline(
    df: pd.DataFrame,
    epochs: int = 100,
    batch_size: int = 16,
    test_size: float = 0.20,
    progress_fn=None,
) -> dict:
    """
    Full end-to-end training + evaluation pipeline.

    Parameters
    ----------
    df          : simulation dataset (output of run_batch_simulations)
    epochs      : training epochs for each model
    batch_size  : mini-batch size
    test_size   : fraction held out for testing
    progress_fn : callable(float 0→1) for Streamlit progress bar

    Returns
    -------
    dict with models, scalers, histories, predictions, and metrics.
    """
    X = prepare_features(df)
    y_reg = df["peak_infected"].values.astype(float)
    y_cls = df["outbreak"].values.astype(int)

    # Normalise
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Stratified split (stratify only when both classes present)
    stratify = y_cls if len(np.unique(y_cls)) > 1 else None
    X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
        X_scaled, y_reg, y_cls,
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )

    # ── Regression ────────────────────────────────────────────────────────
    cbs_reg = []
    if progress_fn:
        cbs_reg.append(StreamlitProgressCallback(epochs, progress_fn, offset=0.0, scale=0.5))

    reg_model = build_regression_model(X_train.shape[1])
    reg_hist = reg_model.fit(
        X_train, yr_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.20,
        callbacks=cbs_reg,
        verbose=0,
    )

    # ── Classification ────────────────────────────────────────────────────
    cbs_cls = []
    if progress_fn:
        cbs_cls.append(StreamlitProgressCallback(epochs, progress_fn, offset=0.5, scale=0.5))

    cls_model = build_classification_model(X_train.shape[1])
    cls_hist = cls_model.fit(
        X_train, yc_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.20,
        callbacks=cbs_cls,
        verbose=0,
    )

    if progress_fn:
        progress_fn(1.0)

    # ── Predictions ───────────────────────────────────────────────────────
    yr_pred = reg_model.predict(X_test, verbose=0).flatten()
    yc_prob = cls_model.predict(X_test, verbose=0).flatten()
    yc_pred = (yc_prob > 0.5).astype(int)

    # ── Metrics ───────────────────────────────────────────────────────────
    reg_mse  = float(mean_squared_error(yr_test, yr_pred))
    reg_rmse = float(np.sqrt(reg_mse))
    reg_mae  = float(mean_absolute_error(yr_test, yr_pred))
    reg_r2   = float(r2_score(yr_test, yr_pred))

    cls_acc  = float(accuracy_score(yc_test, yc_pred))
    cls_f1   = float(f1_score(yc_test, yc_pred, zero_division=0))
    cls_cm   = confusion_matrix(yc_test, yc_pred).tolist()

    return {
        "reg_model":    reg_model,
        "cls_model":    cls_model,
        "scaler":       scaler,
        "X_train":      X_train,
        "X_test":       X_test,
        "yr_train":     yr_train,
        "yr_test":      yr_test,
        "yc_train":     yc_train,
        "yc_test":      yc_test,
        "yr_pred":      yr_pred,
        "yc_pred":      yc_pred,
        "yc_prob":      yc_prob,
        "reg_history":  reg_hist.history,
        "cls_history":  cls_hist.history,
        "metrics": {
            "reg_mse":       reg_mse,
            "reg_rmse":      reg_rmse,
            "reg_mae":       reg_mae,
            "reg_r2":        reg_r2,
            "cls_accuracy":  cls_acc,
            "cls_f1":        cls_f1,
            "cls_cm":        cls_cm,
        },
    }


# ─── Feature Importance ──────────────────────────────────────────────────────

def permutation_importance(
    model: keras.Model,
    X: np.ndarray,
    y: np.ndarray,
    feature_labels: list[str],
    task: str = "regression",
    n_repeats: int = 5,
) -> pd.DataFrame:
    """
    Compute permutation-based feature importance.

    For regression  : importance = increase in MSE when feature is shuffled.
    For classification: importance = decrease in accuracy.

    Fast (~seconds), model-agnostic, and well-calibrated.
    """
    if task == "regression":
        baseline_pred = model.predict(X, verbose=0).flatten()
        baseline_score = mean_squared_error(y, baseline_pred)
        get_score = lambda pred: mean_squared_error(y, pred) - baseline_score
    else:
        baseline_pred = (model.predict(X, verbose=0).flatten() > 0.5).astype(int)
        baseline_score = accuracy_score(y, baseline_pred)
        get_score = lambda pred: baseline_score - accuracy_score(y, (pred > 0.5).astype(int))

    importances = []
    for i in range(X.shape[1]):
        trial_scores = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            np.random.shuffle(X_perm[:, i])
            perm_pred = model.predict(X_perm, verbose=0).flatten()
            trial_scores.append(get_score(perm_pred))
        importances.append(float(np.mean(trial_scores)))

    df = pd.DataFrame({
        "Feature":    feature_labels,
        "Importance": importances,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    return df


def shap_importance(
    model: keras.Model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_labels: list[str],
    n_background: int = 50,
    n_explain: int = 30,
    nsamples: int = 100,
) -> dict:
    """
    Compute SHAP values via KernelExplainer.
    NOTE: slower than permutation importance (~30–120 s).
    Requires the `shap` package.
    """
    try:
        import shap  # type: ignore

        background = shap.sample(X_train, min(n_background, len(X_train)))
        X_exp = X_test[: min(n_explain, len(X_test))]

        def _predict(X):
            return model.predict(X, verbose=0).flatten()

        explainer = shap.KernelExplainer(_predict, background)
        shap_vals = explainer.shap_values(X_exp, nsamples=nsamples)

        mean_abs_shap = np.abs(shap_vals).mean(axis=0)
        summary_df = pd.DataFrame({
            "Feature":    feature_labels,
            "Mean |SHAP|": mean_abs_shap,
        }).sort_values("Mean |SHAP|", ascending=False).reset_index(drop=True)

        return {
            "shap_values":  shap_vals,
            "X_explain":    X_exp,
            "summary_df":   summary_df,
            "feature_labels": feature_labels,
            "error":        None,
        }
    except ImportError:
        return {"error": "shap package not installed. Run: pip install shap"}
    except Exception as exc:
        return {"error": str(exc)}
