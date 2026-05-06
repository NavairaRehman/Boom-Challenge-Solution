# Boom: Trajectory Unknown Challenge Solution (By GeMorph)

Note: the competition submission file is generated at [forward_prediction/model_artifacts/predictions.csv](forward_prediction/model_artifacts/predictions.csv).


## Overview


The challenge has two parts: 
- **Forward prediction**: Mandatory for your submission to be accepted; build a physics-based, data-driven predictive model to predict ejecta outcomes given impact scenarios.
- **Inverse design**: Optional but provides extra points in your score; using your trained model and an efficient search algorithm, propose 20 impact scenarios with ejecta outcomes that satisfy a given set of constraints.

---

## Software Requirements

**Dependencies:**
```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
tensorflow>=2.10.0
```

**Recommended Conda Setup:**
Create a Conda environment with Python 3.12 and activate it:
```bash
conda create -n boom python=3.12 -y
conda activate boom
```

**Installation:**
Install the required packages with pip:
```bash
pip install -r requirements.txt
```

**Supported Platforms:**
- Python 3.8+
- macOS 10.15+, Ubuntu 18.04+, Windows 10+
- CUDA 11.8+ (for GPU acceleration with TensorFlow)
- cuDNN 8.6+ (for GPU support)

---

## Hardware Requirements

**Minimum Requirements:**
- CPU: 4+ cores
- RAM: 8GB
- Storage: 2GB

**Inference Requirements:**
- Inference time: ~5-10 seconds on CPU

---

## External Dependencies

- **Pre-trained models**: None (models trained from scratch on provided data)
- **External datasets**: None
- **APIs**: None
- **Data sources**:
  - `forward_prediction/train.csv` - Training parameters (provided)
  - `forward_prediction/train_labels.csv` - Training labels (provided)
  - `forward_prediction/test.csv` - Test parameters (provided)

---

## Run/Reproduction Steps

### 1. Training the Model

**Step 1: Prepare the data**
```bash
cd forward_prediction
```

**Step 2: Run the training script**
```bash
python train_models.py
```

This script will:
- Load training data from `train.csv` and `train_labels.csv`
- Engineer 50+ derived physical features
- Split into train/validation sets (80/20)
- Train an MLP neural network with optimal hyperparameters
- Evaluate on validation set and print metrics
- Save the following artifacts:
  - `model_artifacts/final_model_mlp.keras` - Trained model
  - `model_artifacts/x_scaler_mlp.pkl` - Feature scaler
  - `model_artifacts/y_scaler_mlp.pkl` - Target scaler
  - `model_artifacts/target_cols_mlp.json` - Target column names

**Expected output:**
```
Loading training data...
Loaded X samples with Y features
Training model...
Epoch 1/300
...
Training Results:
Weighted Score: XX.XXX
```

**Training details:**
- Feature engineering includes: impact intensity, shell parameters, fracture response, ejecta dynamics, fragmentation distributions, characteristic length scales
- Only 25 selected features are used for model training (filtered for optimal performance)
- Model uses weighted MSE loss based on target importance

### 2. Making Predictions

**Step 1: Run the prediction script**
```bash
python predict.py
```

This script will:
- Load test data from `test.csv`
- Apply the same feature engineering as training
- Load the trained model and preprocessing artifacts
- Generate predictions for all test scenarios
- Inverse transform predictions to original scale
- Save results to `model_artifacts/predictions.csv`

**Expected output:**
```
Loading and preparing test data...
Loaded test data with shape (N, 25)

Loading model and artifacts...
Model loaded from model_artifacts/final_model_mlp.keras
...
Making predictions...
Predictions shape: (N, 6)

Saving predictions...
Predictions saved to model_artifacts/predictions.csv

First few predictions:
        P80  fines_frac  oversize_frac   R95  R50_fines  R50_oversize
0   XX.XXX    X.XXX      X.XXX         XX.X    XX.X       XX.X
...
```

### 3. Complete Workflow Example

```bash
# Navigate to forward prediction directory
cd forward_prediction

# Train model
python train_models.py

# Make predictions
python predict.py

# Verify output
head model_artifacts/predictions.csv

# Submit results
cp model_artifacts/predictions.csv prediction_submission.csv
```

---

## Module Structure

### `data_prep.py` - Data Preparation
Handles data loading and feature engineering.
- `load_train_data(params_path, labels_path)` - Load training data with features
- `load_test_data(test_path)` - Load test data with features
- `engineer_features(params_df)` - Create 50+ derived features
- `transform_y(df)` - Apply log1p/logit transformations
- `inverse_transform_y(arr, cols)` - Reverse transformations

### `train_models.py` - Model Training
Trains and saves the MLP model.
- `train_model()` - Train MLP with preprocessing
- `save_model_artifacts()` - Save model and scalers
- `score()` - Compute weighted evaluation metrics

### `predict.py` - Inference
Loads model and makes predictions.
- `load_model_artifacts()` - Load trained model and preprocessors
- `make_predictions()` - Generate predictions with inverse transformations
- `save_predictions()` - Save to CSV 

---

## Inverse Design

*(Content to be added)*
