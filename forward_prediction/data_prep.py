# -*- coding: utf-8 -*-
"""Data Preparation Module

Handles loading, feature engineering, and transformations for the Boom Challenge.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

np.set_printoptions(suppress=True)

# ============================================================================
# TRANSFORMATION FUNCTIONS
# ============================================================================

LOG1P_COLS = ["R95", "R50_fines", "R50_oversize"]
LOGIT_COLS = ["fines_frac"]

def transform_y(df):
    """Transform target variables using log1p and logit transformations."""
    df = df.copy()

    for c in LOG1P_COLS:
        if c in df.columns:
            df[c] = np.log1p(df[c])

    for c in LOGIT_COLS:
        if c in df.columns:
            eps = 1e-6
            p = df[c].clip(eps, 1 - eps)
            df[c] = np.log(p / (1 - p))

    return df


def inverse_transform_y(arr, cols):
    """Inverse transform target variables."""
    arr = arr.copy()

    col_idx = {c: i for i, c in enumerate(cols)}

    for c in LOG1P_COLS:
        if c in col_idx:
            arr[:, col_idx[c]] = np.expm1(arr[:, col_idx[c]])

    for c in LOGIT_COLS:
        if c in col_idx:
            z = arr[:, col_idx[c]]
            arr[:, col_idx[c]] = 1 / (1 + np.exp(-z))

    return arr


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def engineer_features(params_df):
    """
    Perform comprehensive feature engineering on parameters.
    
    Parameters
    ----------
    params_df : pd.DataFrame
        DataFrame with raw parameters
        
    Returns
    -------
    pd.DataFrame
        DataFrame with engineered features
    """
    X = params_df.copy()
    eps = 1e-8

    # Extract raw parameters
    E = X["energy"]
    theta = X["angle_rad"]
    C = X["coupling"]
    S = X["strength"]
    P = X["porosity"]
    G = X["gravity"]
    A = X["atmosphere"]
    F = X["shape_factor"]

    # --------- Derived physical fields ---------
    I = E * C
    I_n = E * C * (np.sin(theta) ** 2)
    I_t = E * C * (np.cos(theta) ** 2)
    S_eff = S * (1 - P)
    A_eff = np.exp(-A)

    r = np.sqrt(E / (S + eps))
    t = F * r
    u = np.sqrt(2 * E * C / (1 - P + eps))
    strain_rate = u / (r + eps)

    # --------- Fracture / material response ---------
    strain_rate_eff = (E * C * (np.sin(theta) ** 2)) / (S * (1 - P + eps))
    c_eff = np.sqrt(S / (1 - P + eps))

    Gamma = S / (F * (1 - P + eps))
    K_f = np.sqrt(S * Gamma)

    s = np.sqrt(Gamma / (S * (strain_rate ** 2) + eps))
    mu = S * (Gamma / (S * (strain_rate ** 2) + eps))

    N_frag = strain_rate_eff ** (2/3)

    beta = 0.5 + 0.5 * F / (1 + F)

    sigma = S / (1 - P + eps)
    strain = strain_rate * (np.sqrt(E * C) / (S + eps))

    # --------- Ejecta / dynamics ---------
    v_launch = np.sqrt(E * C) * np.sin(theta) * np.sqrt(S / (1 - P + eps))
    Psi = 1 / (1 + A * mu)

    R = (v_launch ** 2 / (G + eps)) * Psi

    # --------- Fragmentation distributions ---------
    mu_dist = S * (s ** 2)
    N0 = 1 / (mu_dist + eps)

    P80_proxy = np.power(mu_dist + eps, 1/3)

    # --------- Add to dataframe ---------
    X["impact_intensity"] = I
    X["normal_intensity"] = I_n
    X["tangential_intensity"] = I_t
    X["S_eff"] = S_eff
    X["A_eff"] = A_eff

    X["r_shell"] = r
    X["t_shell"] = t
    X["u_velocity"] = u
    X["strain_rate"] = strain_rate

    X["strain_rate_eff"] = strain_rate_eff
    X["c_eff"] = c_eff
    X["Gamma"] = Gamma
    X["K_f"] = K_f
    X["spacing_s"] = s
    X["mu_frag"] = mu
    X["N_frag"] = N_frag
    X["beta_weibull"] = beta
    X["sigma_strength"] = sigma
    X["strain"] = strain

    X["v_launch"] = v_launch
    X["Psi"] = Psi
    X["R_range"] = R

    X["mu_dist"] = mu_dist
    X["N0"] = N0
    X["P80_proxy"] = P80_proxy

    # --------- NEW features ---------
    X["Q_shock"] = I_n / (S_eff + eps)
    X["D_proxy"] = P * E * C / (S + eps)
    X["J_jet"] = (E * C * np.sin(theta) * np.cos(theta)) / (S_eff + eps)
    X["R_asym"] = R * np.sin(theta) * np.cos(theta)

    # --------- Characteristic length scales ---------
    X["l0"] = (c_eff / (strain_rate_eff**2 + eps)) ** (1/3)
    X["N_l0"] = 1 / (X["l0"] + eps)

    X["strain_rate_eff"] = np.sqrt(
        X["energy"] * X["coupling"]
    ) / (X["strength"] * (1 - X["porosity"]) + eps)

    X["Gamma"] = X["strength"] / (X["shape_factor"] + eps)

    X["x0"] = (
        X["Gamma"] / (X["strain_rate_eff"]**2 + eps)
    ) ** (1/3)

    X["N_x0"] = 1 / (X["x0"] + eps)

    # --------- Fragmentation indices ---------
    X["lambda_survival"] = (
        X["strength"] * X["strain_rate_eff"]
    ) / (X["Gamma"] + eps)

    X["epsilon_f"] = (
        0.01 + X["strain_rate_eff"] ** (2/3)
    )

    # --------- Density and spacing ---------
    X["rho_proxy"] = X["strength"] * (1 - X["porosity"])

    X["strain_rate_alt"] = np.sqrt(
        X["energy"] * X["coupling"]
    ) / (X["r_shell"] + eps)

    X["spacing_s_alt"] = (
        X["Gamma"] / (X["rho_proxy"] * (X["strain_rate"]**2) + eps)
    ) ** (1/3)

    # --------- Mott-inspired fragment scale ---------
    X["mu_mott"] = (
        (X["t_shell"] ** (5/3)) *
        np.power(X["energy"] * X["coupling"] + eps, -2/3)
    )

    X["N_mu"] = 1 / (X["mu_mott"] + eps)
    X["beta_eff"] = 0.5 + 0.5 * (
        X["shape_factor"] / (1 + X["shape_factor"])
    )

    # --------- Interaction features ---------
    X["energy_sin_angle"] = X["energy"] * np.sin(X["angle_rad"])
    X["strength_porosity"] = X["strength"] * X["porosity"]
    X["gravity_atmosphere"] = X["gravity"] * X["atmosphere"]

    return X


def load_train_data(params_path, labels_path):
    """
    Load and prepare training data with engineered features.
    
    Parameters
    ----------
    params_path : str
        Path to training parameters CSV
    labels_path : str
        Path to training labels CSV
        
    Returns
    -------
    tuple
        (X_engineered, y, target_cols)
    """
    params = pd.read_csv(params_path)
    labels = pd.read_csv(labels_path)
    
    X_engineered = engineer_features(params)
    
    # Select only the specified features
    selected_features = ['gravity', 'l0', 'porosity', 'impact_intensity', 'strength_porosity',
                        'strain_rate_eff', 'gravity_atmosphere', 'angle_rad', 'r_shell',
                        'energy', 'tangential_intensity', 'R_asym', 'N_frag', 'R_range',
                        'strength', 'c_eff', 'mu_frag', 'coupling', 't_shell', 'N0',
                        'shape_factor', 'v_launch', 'N_mu', 'atmosphere', 'spacing_s']
    
    X_engineered = X_engineered[selected_features]
    target_cols = list(labels.columns)
    
    return X_engineered, labels, target_cols


def load_test_data(test_path):
    """
    Load and prepare test data with engineered features.
    
    Parameters
    ----------
    test_path : str
        Path to test parameters CSV
        
    Returns
    -------
    pd.DataFrame
        Test data with selected engineered features
    """
    test_params = pd.read_csv(test_path)
    X_test_engineered = engineer_features(test_params)
    
    # Select only the specified features
    selected_features = ['gravity', 'l0', 'porosity', 'impact_intensity', 'strength_porosity',
                        'strain_rate_eff', 'gravity_atmosphere', 'angle_rad', 'r_shell',
                        'energy', 'tangential_intensity', 'R_asym', 'N_frag', 'R_range',
                        'strength', 'c_eff', 'mu_frag', 'coupling', 't_shell', 'N0',
                        'shape_factor', 'v_launch', 'N_mu', 'atmosphere', 'spacing_s']
    
    return X_test_engineered[selected_features]
