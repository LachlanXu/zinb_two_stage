"""
Statistical Utilities for Two-Stage Mixed Effects Model
"""

import numpy as np
from scipy import stats
from typing import Tuple, List, Optional


def jackknife_se(estimates: np.ndarray) -> np.ndarray:
    """
    Calculate Jackknife standard errors.
    
    Parameters
    ----------
    estimates : np.ndarray
        Array of shape (n_samples, n_parameters) containing 
        leave-one-out estimates
        
    Returns
    -------
    np.ndarray
        Standard errors for each parameter
    """
    n = len(estimates)
    mean_est = np.mean(estimates, axis=0)
    
    # Jackknife variance formula
    variance = ((n - 1) / n) * np.sum((estimates - mean_est) ** 2, axis=0)
    
    return np.sqrt(variance)


def coverage_probability(true_value: float, estimates: np.ndarray, 
                        se: np.ndarray, alpha: float = 0.05) -> float:
    """
    Calculate coverage probability of confidence intervals.
    
    Parameters
    ----------
    true_value : float
        True parameter value
    estimates : np.ndarray
        Point estimates from simulations
    se : np.ndarray
        Standard errors from simulations
    alpha : float
        Significance level (default 0.05 for 95% CI)
        
    Returns
    -------
    float
        Coverage probability
    """
    z = stats.norm.ppf(1 - alpha / 2)
    
    lower = estimates - z * se
    upper = estimates + z * se
    
    covered = (lower <= true_value) & (true_value <= upper)
    
    return np.mean(covered)


def kaplan_meier_estimator(time: np.ndarray, event: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate Kaplan-Meier survival estimates.
    
    Parameters
    ----------
    time : np.ndarray
        Observed times
    event : np.ndarray
        Event indicators (1=event, 0=censored)
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Unique times and survival probabilities
    """
    # Sort by time
    order = np.argsort(time)
    time = time[order]
    event = event[order]
    
    unique_times = np.unique(time)
    n = len(time)
    
    survival = np.ones(len(unique_times))
    n_at_risk = n
    
    for i, t in enumerate(unique_times):
        mask = time == t
        n_events = np.sum(event[mask])
        n_censored = np.sum(~event[mask].astype(bool))
        
        if n_at_risk > 0:
            survival[i] = survival[i-1] if i > 0 else 1.0
            survival[i] *= (1 - n_events / n_at_risk)
        
        n_at_risk -= (n_events + n_censored)
    
    return unique_times, survival


def kaplan_meier_weights(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    """
    Calculate Kaplan-Meier weights for censored data.
    G(Yi) for each observation.
    
    Parameters
    ----------
    time : np.ndarray
        Observed times
    event : np.ndarray
        Event indicators (1=event observed, 0=censored)
        
    Returns
    -------
    np.ndarray
        G(Yi) for each observation (censoring survival function)
    """
    n = len(time)
    
    # For censoring survival function, we treat censoring as the "event"
    # and actual events as "censored"
    censoring_indicator = 1 - event
    
    # Get KM estimate for censoring distribution
    unique_times, km_survival = kaplan_meier_estimator(time, censoring_indicator)
    
    # Get G(Yi) for each observation
    weights = np.ones(n)
    for i in range(n):
        # Find the survival probability at time Yi
        idx = np.searchsorted(unique_times, time[i], side='right') - 1
        if idx >= 0:
            weights[i] = max(km_survival[idx], 1e-10)  # Avoid division by zero
        else:
            weights[i] = 1.0
    
    return weights


def weighted_least_squares(X: np.ndarray, y: np.ndarray, 
                          weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Weighted least squares estimation.
    
    Parameters
    ----------
    X : np.ndarray
        Design matrix (n x p)
    y : np.ndarray
        Response variable (n,)
    weights : np.ndarray
        Weights (n,)
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Coefficient estimates and their standard errors
    """
    # Apply weights
    W = np.diag(np.sqrt(weights))
    X_w = W @ X
    y_w = W @ y
    
    # WLS estimate: (X'WX)^{-1} X'Wy
    XtWX = X_w.T @ X_w
    XtWy = X_w.T @ y_w
    
    try:
        beta = np.linalg.solve(XtWX, XtWy)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(XtWX, XtWy, rcond=None)[0]
    
    # Residuals and variance estimate
    residuals = y - X @ beta
    n, p = X.shape
    sigma2 = np.sum(weights * residuals**2) / (n - p)
    
    # Standard errors
    try:
        var_beta = sigma2 * np.linalg.inv(XtWX)
    except np.linalg.LinAlgError:
        var_beta = sigma2 * np.linalg.pinv(XtWX)
    
    se = np.sqrt(np.diag(var_beta))
    
    return beta, se


def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """
    Benjamini-Hochberg procedure for multiple testing correction.
    
    Parameters
    ----------
    p_values : np.ndarray
        Array of p-values
    alpha : float
        Family-wise error rate
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Adjusted p-values and rejection indicators
    """
    n = len(p_values)
    sorted_idx = np.argsort(p_values)
    sorted_p = p_values[sorted_idx]
    
    # Calculate adjusted p-values
    adjusted = np.zeros(n)
    adjusted[n-1] = sorted_p[n-1]
    for i in range(n-2, -1, -1):
        adjusted[i] = min(adjusted[i+1], sorted_p[i] * n / (i + 1))
    
    # Map back to original order
    adjusted_original = np.zeros(n)
    adjusted_original[sorted_idx] = adjusted
    
    # Determine rejections
    rejected = adjusted_original <= alpha
    
    return adjusted_original, rejected
