# -*- coding: utf-8 -*-
"""Prediction Module

Loads trained models and makes predictions on test data.
"""

import numpy as np
import pandas as pd
import pickle
import json
import tensorflow as tf
from tensorflow import keras

from data_prep import load_test_data, inverse_transform_y

# ============================================================================
# LOSS FUNCTION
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


def load_model_artifacts(model_path, x_scaler_path, y_scaler_path, cols_path):
    """
    Load trained model and preprocessing objects.
    
    Parameters
    ----------
    model_path : str
        Path to saved model
    x_scaler_path : str
        Path to saved feature scaler
    y_scaler_path : str
        Path to saved target scaler
    cols_path : str
        Path to saved column names (JSON)
        
    Returns
    -------
    tuple
        (model, x_scaler, y_scaler, target_cols)
    """
    model = keras.models.load_model(model_path, custom_objects={'weighted_mse': weighted_mse})
    
    with open(x_scaler_path, 'rb') as f:
        x_scaler = pickle.load(f)
    
    with open(y_scaler_path, 'rb') as f:
        y_scaler = pickle.load(f)
    
    with open(cols_path, 'r') as f:
        target_cols = json.load(f)
    
    print(f"Model loaded from {model_path}")
    print(f"Feature scaler loaded from {x_scaler_path}")
    print(f"Target scaler loaded from {y_scaler_path}")
    print(f"Target columns: {target_cols}")
    
    return model, x_scaler, y_scaler, target_cols


def make_predictions(X_test, model, x_scaler, y_scaler, target_cols):
    """
    Make predictions on test data.
    
    Parameters
    ----------
    X_test : pd.DataFrame
        Test features
    model : keras.Model
        Trained model
    x_scaler : StandardScaler
        Feature scaler
    y_scaler : StandardScaler
        Target scaler
    target_cols : list
        Target column names
        
    Returns
    -------
    np.ndarray
        Predictions in original scale
    """
    # Scale test features
    X_test_scaled = x_scaler.transform(X_test.values)
    
    # Make predictions
    pred_scaled = model.predict(X_test_scaled, verbose=0)
    
    # Inverse scale
    pred_transformed = y_scaler.inverse_transform(pred_scaled)
    
    # Inverse transform (logit, log1p)
    pred_original = inverse_transform_y(pred_transformed, target_cols)
    
    return pred_original


def save_predictions(predictions, target_cols, output_path):
    """
    Save predictions to CSV file.
    
    Parameters
    ----------
    predictions : np.ndarray
        Predictions from the model
    target_cols : list
        Target column names
    output_path : str
        Path to save predictions CSV
    """
    predictions_df = pd.DataFrame(predictions, columns=target_cols)
    predictions_df.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")
    return predictions_df


# ============================================================================
# MAIN PREDICTION SCRIPT
# ============================================================================

if __name__ == "__main__":
    # Paths
    TEST_PATH = "test.csv"
    MODEL_LOAD_PATH = "model_artifacts/final_model_mlp.keras"
    X_SCALER_LOAD_PATH = "model_artifacts/x_scaler_mlp.pkl"
    Y_SCALER_LOAD_PATH = "model_artifacts/y_scaler_mlp.pkl"
    COLS_LOAD_PATH = "model_artifacts/target_cols_mlp.json"
    OUTPUT_PATH = "model_artifacts/predictions.csv"
    
    # Load test data with engineered features
    print("Loading and preparing test data...")
    X_test = load_test_data(TEST_PATH)
    print(f"Loaded test data with shape {X_test.shape}")
    
    # Load model and artifacts
    print("\nLoading model and artifacts...")
    model, x_scaler, y_scaler, target_cols = load_model_artifacts(
        MODEL_LOAD_PATH, X_SCALER_LOAD_PATH, Y_SCALER_LOAD_PATH, COLS_LOAD_PATH
    )
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = make_predictions(X_test, model, x_scaler, y_scaler, target_cols)
    print(f"Predictions shape: {predictions.shape}")
    
    # Save predictions
    print("\nSaving predictions...")
    predictions_df = save_predictions(predictions, target_cols, OUTPUT_PATH)
    print("\nFirst few predictions:")
    print(predictions_df.head())
