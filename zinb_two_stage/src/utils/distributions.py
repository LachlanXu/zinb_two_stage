"""
Zero-Inflated Negative Binomial Distribution Utilities
Based on Wang, Reyes-Gibby & Shete (2021) Statistics in Biosciences
"""

import numpy as np
from scipy import stats
from scipy.special import gammaln, digamma
from typing import Tuple, Optional


def rzinb(n: int, mu: float, k: float, pi: float, random_state: Optional[int] = None) -> np.ndarray:
    """
    Generate random samples from Zero-Inflated Negative Binomial distribution.
    
    Parameters
    ----------
    n : int
        Number of samples to generate
    mu : float
        Mean of the negative binomial component
    k : float
        Dispersion parameter (size) of the negative binomial
    pi : float
        Probability of structural zero (0 < pi < 1)
    random_state : int, optional
        Random seed for reproducibility
        
    Returns
    -------
    np.ndarray
        Random samples from ZINB distribution
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Generate binary indicator for structural zeros
    is_structural_zero = np.random.binomial(1, pi, n)
    
    # Generate counts from negative binomial for non-structural zeros
    # scipy uses p = k/(k+mu) parameterization
    p = k / (k + mu)
    nb_samples = np.random.negative_binomial(k, p, n)
    
    # Combine: structural zeros get 0, others get NB samples
    samples = np.where(is_structural_zero == 1, 0, nb_samples)
    
    return samples.astype(int)


def rzinb_vectorized(mu: np.ndarray, k: float, pi: np.ndarray, 
                     random_state: Optional[int] = None) -> np.ndarray:
    """
    Generate random samples from ZINB with vectorized parameters.
    
    Parameters
    ----------
    mu : np.ndarray
        Array of means for negative binomial component
    k : float
        Dispersion parameter
    pi : np.ndarray
        Array of structural zero probabilities
    random_state : int, optional
        Random seed
        
    Returns
    -------
    np.ndarray
        Random samples
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n = len(mu)
    
    # Generate structural zero indicators
    is_structural_zero = np.random.binomial(1, pi)
    
    # Generate NB samples
    p = k / (k + mu)
    # Clip p to valid range
    p = np.clip(p, 1e-10, 1 - 1e-10)
    
    nb_samples = np.zeros(n, dtype=int)
    for i in range(n):
        nb_samples[i] = np.random.negative_binomial(k, p[i])
    
    # Combine
    samples = np.where(is_structural_zero == 1, 0, nb_samples)
    
    return samples.astype(int)


def zinb_loglik(x: np.ndarray, mu: np.ndarray, k: float, pi: np.ndarray) -> float:
    """
    Calculate log-likelihood for ZINB distribution.
    
    Parameters
    ----------
    x : np.ndarray
        Observed counts
    mu : np.ndarray
        Mean of NB component
    k : float
        Dispersion parameter
    pi : np.ndarray
        Structural zero probability
        
    Returns
    -------
    float
        Log-likelihood value
    """
    ll = 0.0
    
    for i in range(len(x)):
        if x[i] == 0:
            # P(X=0) = pi + (1-pi) * (k/(k+mu))^k
            p_zero = pi[i] + (1 - pi[i]) * (k / (k + mu[i])) ** k
            ll += np.log(max(p_zero, 1e-300))
        else:
            # P(X=x) = (1-pi) * NB(x; k, mu)
            log_nb = (gammaln(x[i] + k) - gammaln(x[i] + 1) - gammaln(k) +
                     k * np.log(k / (k + mu[i])) +
                     x[i] * np.log(mu[i] / (k + mu[i])))
            ll += np.log(max(1 - pi[i], 1e-300)) + log_nb
    
    return ll


def expit(x: np.ndarray) -> np.ndarray:
    """Logistic function (inverse logit)."""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def logit(p: np.ndarray) -> np.ndarray:
    """Logit function."""
    p = np.clip(p, 1e-10, 1 - 1e-10)
    return np.log(p / (1 - p))
