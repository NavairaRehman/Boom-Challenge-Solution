# -*- coding: utf-8 -*-
"""Model Training Module

Trains and saves models for the Boom Challenge forward prediction task.
"""

import numpy as np
import pandas as pd
import pickle
import random
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from data_prep import load_train_data, transform_y, inverse_transform_y

# ============================================================================
# REPRODUCIBILITY
# ============================================================================

RANDOM_SEED = 1

def set_seeds(seed=RANDOM_SEED):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # For complete reproducibility on GPU
    tf.config.experimental.enable_op_determinism()

# ============================================================================
# CONSTANTS
# ============================================================================

WEIGHTS = {
    "P80": 0.30,
    "R95": 0.20,
    "fines_frac": 0.15,
    "oversize_frac": 0.15,
    "R50_fines": 0.10,
    "R50_oversize": 0.10,
}

# Default MLP hyperparameters
MLP_DEFAULT_PARAMS = {
    'units1': 192,
    'units2': 160,
    'units3': 48,
    'dropout': 0.21222532296554386,
    'lr': 0.00017570356772285647,
    'batch_size': 32
}


# ============================================================================
# LOSS AND METRIC FUNCTIONS
# ============================================================================

target_weights = tf.constant(
    [0.30, 0.15, 0.15, 0.20, 0.10, 0.10],
    dtype=tf.float32
)


def weighted_mse(y_true, y_pred):
    """Compute weighted MSE loss."""
    err = tf.square(y_true - y_pred)
    weighted_err = err * target_weights
    return tf.reduce_mean(tf.reduce_sum(weighted_err, axis=-1))


def smape(y_true, y_pred):
    """Compute Symmetric Mean Absolute Percentage Error."""
    return np.mean(
        2 * np.abs(y_pred - y_true) /
        (np.abs(y_true) + np.abs(y_pred) + 1e-8)
    )


def score(y_true_df, y_pred, cols):
    """
    Compute weighted score and individual metrics.
    
    Parameters
    ----------
    y_true_df : pd.DataFrame
        True values
    y_pred : np.ndarray
        Predicted values
    cols : list
        Column names
        
    Returns
    -------
    dict
        Dictionary with weighted_score, individual metrics
    """
    y_true = y_true_df[cols].values

    total_weighted_error = 0
    individual_accuracy_percentages = []
    individual_weighted_errors = []

    for i, c in enumerate(cols):
        raw_error_metric = 0
        accuracy_percentage_for_display = 0

        if c in ["fines_frac", "oversize_frac"]:
            raw_error_metric = smape(y_true[:, i], y_pred[:, i])
            accuracy_percentage_for_display = 100 - (raw_error_metric * 100)
        else:  # MAE
            raw_error_metric = mean_absolute_error(y_true[:, i], y_pred[:, i])
            mean_true_value = np.mean(y_true[:, i])
            if mean_true_value == 0:
                accuracy_percentage_for_display = 100.0 if raw_error_metric == 0 else 0.0
            else:
                percentage_error_for_display = (raw_error_metric / mean_true_value) * 100
                accuracy_percentage_for_display = 100 - percentage_error_for_display

        total_weighted_error += WEIGHTS[c] * raw_error_metric
        individual_accuracy_percentages.append(accuracy_percentage_for_display)
        individual_weighted_errors.append(WEIGHTS[c] * raw_error_metric)

    formatted_accuracies_list = [f"{val:.3f}" for val in individual_accuracy_percentages]
    formatted_errors_list = [f"{val:.3f}" for val in individual_weighted_errors]
    
    return {
        "weighted_score": float(f"{100 / (1 + total_weighted_error):.3f}"),
        "individual_weighted_errors": str(formatted_errors_list),
        "individual_accuracy_percentages": str(formatted_accuracies_list)
    }


# ============================================================================
# MODEL BUILDING
# ============================================================================

def build_mlp_from_params(n_features, n_targets, params):
    """
    Build MLP model from hyperparameters.
    
    Parameters
    ----------
    n_features : int
        Number of input features
    n_targets : int
        Number of output targets
    params : dict
        Hyperparameters dictionary
        
    Returns
    -------
    keras.Model
        Compiled model
    """
    inp = keras.Input(shape=(n_features,))
    x = layers.Dense(params["units1"], activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(params["dropout"])(x)

    x = layers.Dense(params["units2"], activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(params["dropout"])(x)

    x = layers.Dense(params["units3"], activation="relu")(x)
    x = layers.Dropout(params["dropout"])(x)

    out = layers.Dense(n_targets, activation="linear")(x)
    model = keras.Model(inp, out)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=params["lr"]),
        loss=weighted_mse
    )
    return model


# ============================================================================
# TRAINING PIPELINE
# ============================================================================

def train_model(X_df, y_df, train_idx, val_idx, mlp_params=None, epochs=300, verbose=1):
    """
    Train MLP model on the provided data.
    
    Parameters
    ----------
    X_df : pd.DataFrame
        Feature dataframe
    y_df : pd.DataFrame
        Target dataframe
    train_idx : np.ndarray
        Training indices
    val_idx : np.ndarray
        Validation indices
    mlp_params : dict, optional
        Hyperparameters (uses defaults if None)
    epochs : int
        Number of training epochs
    verbose : int
        Verbosity level
        
    Returns
    -------
    tuple
        (model, x_scaler, y_scaler, metrics, target_cols)
    """
    mlp_params = mlp_params or MLP_DEFAULT_PARAMS

    # Split data
    X_train_df = X_df.iloc[train_idx].copy()
    X_val_df = X_df.iloc[val_idx].copy()

    y_train_raw_df = y_df.iloc[train_idx].copy()
    y_val_raw_df = y_df.iloc[val_idx].copy()

    # Transform targets
    y_train_transformed_df = transform_y(y_train_raw_df)
    y_val_transformed_df = transform_y(y_val_raw_df)

    # Scale features
    x_scaler = StandardScaler()
    X_train_scaled = x_scaler.fit_transform(X_train_df.values)
    X_val_scaled = x_scaler.transform(X_val_df.values)

    # Scale targets
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train_transformed_df.values)
    y_val_scaled = y_scaler.transform(y_val_transformed_df.values)

    n_features = X_train_scaled.shape[1]
    n_targets = y_train_scaled.shape[1]
    target_cols = list(y_df.columns)

    # Build and train model
    model = build_mlp_from_params(n_features, n_targets, mlp_params)
    model.fit(
        X_train_scaled, y_train_scaled,
        validation_data=(X_val_scaled, y_val_scaled),
        epochs=epochs,
        batch_size=mlp_params["batch_size"],
        verbose=verbose,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=25,
                restore_best_weights=True
            )
        ]
    )

    # Evaluate
    val_pred_scaled = model.predict(X_val_scaled, verbose=0)
    val_pred_transformed = y_scaler.inverse_transform(val_pred_scaled)
    val_pred_original = inverse_transform_y(val_pred_transformed, target_cols)
    metrics = score(y_val_raw_df, val_pred_original, target_cols)

    return model, x_scaler, y_scaler, metrics, target_cols


def save_model_artifacts(model, x_scaler, y_scaler, target_cols, model_path, scalers_x_path, scalers_y_path, cols_path="model_artifacts/target_cols_mlp.json"):
    """
    Save trained model and preprocessing objects.
    
    Parameters
    ----------
    model : keras.Model
        Trained model
    x_scaler : StandardScaler
        Feature scaler
    y_scaler : StandardScaler
        Target scaler
    target_cols : list
        Target column names
    model_path : str
        Path to save model
    scalers_x_path : str
        Path to save feature scaler
    scalers_y_path : str
        Path to save target scaler
    cols_path : str
        Path to save column names (JSON)
    """
    import json
    import os
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(model_path) if os.path.dirname(model_path) else ".", exist_ok=True)
    
    model.save(model_path)
    
    with open(scalers_x_path, 'wb') as f:
        pickle.dump(x_scaler, f)
    
    with open(scalers_y_path, 'wb') as f:
        pickle.dump(y_scaler, f)
    
    with open(cols_path, 'w') as f:
        json.dump(target_cols, f)
    
    print(f"Model saved to {model_path}")
    print(f"Feature scaler saved to {scalers_x_path}")
    print(f"Target scaler saved to {scalers_y_path}")
    print(f"Columns saved to {cols_path}")


# ============================================================================
# MAIN TRAINING SCRIPT
# ============================================================================

if __name__ == "__main__":
    # Set seeds for reproducibility
    set_seeds(RANDOM_SEED)
    
    # Paths
    TRAIN_PATH = "train.csv"
    LABELS_PATH = "train_labels.csv"
    MODEL_SAVE_PATH = "model_artifacts/final_model_mlp.keras"
    SCALERS_X_SAVE_PATH = "model_artifacts/x_scaler_mlp.pkl"
    SCALERS_Y_SAVE_PATH = "model_artifacts/y_scaler_mlp.pkl"
    COLS_SAVE_PATH = "model_artifacts/target_cols_mlp.json"
    
    # Load data
    print("Loading training data...")
    X, y, target_cols = load_train_data(TRAIN_PATH, LABELS_PATH)
    print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features")
    
    # Create train/val split
    all_idx = np.arange(len(y))
    train_idx, val_idx = train_test_split(all_idx, test_size=0.2, random_state=RANDOM_SEED)
    
    # Train model
    print("Training model...")
    model, x_scaler, y_scaler, metrics, _ = train_model(
        X, y, train_idx, val_idx,
        mlp_params=MLP_DEFAULT_PARAMS,
        epochs=300,
        verbose=1
    )
    
    # Print results
    print("\nTraining Results:")
    print(f"Weighted Score: {metrics['weighted_score']}")
    print(f"Individual Accuracy %: {metrics['individual_accuracy_percentages']}")
    
    # Save model and artifacts
    print("\nSaving model and artifacts...")
    save_model_artifacts(model, x_scaler, y_scaler, target_cols, 
                        MODEL_SAVE_PATH, SCALERS_X_SAVE_PATH, SCALERS_Y_SAVE_PATH, COLS_SAVE_PATH)
