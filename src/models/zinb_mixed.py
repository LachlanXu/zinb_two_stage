"""
Zero-Inflated Negative Binomial Mixed Effects Model
Stage 1 of the Two-Stage approach

Based on Wang, Reyes-Gibby & Shete (2021) Statistics in Biosciences
"""

import numpy as np
from scipy import optimize
from scipy.special import gammaln
from typing import Tuple, Optional, Dict, List
import warnings


class ZINBMixedModel:
    """
    Zero-Inflated Negative Binomial Mixed Effects Model.
    
    Supports two variants:
    - Simplified: Random intercept + slope in NB component, fixed pi
    - Extended: Random intercept + slope in NB component, random intercept in logistic component
    
    Model specification:
    NB component: log(mu_ij) = offset_ij + a0 + a_i0 + (a1 + a_i1) * t_ij
    Logistic component: logit(pi_ij) = a0_tilde + a_i0_tilde (extended) or constant (simplified)
    """
    
    def __init__(self, model_type: str = 'simplified', max_iter: int = 200, 
                 tol: float = 1e-4, verbose: bool = False): # tol原来设置为1e-6，改为1e-4以加快收敛
        """
        Initialize ZINB Mixed Model.
        
        Parameters
        ----------
        model_type : str
            'simplified' or 'extended'
        max_iter : int
            Maximum iterations for optimization
        tol : float
            Convergence tolerance
        verbose : bool
            Print optimization progress
        """
        self.model_type = model_type
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        
        # Model parameters (to be estimated)
        self.a0 = None  # Fixed intercept (NB)
        self.a1 = None  # Fixed slope (NB)
        self.a0_tilde = None  # Fixed intercept (logistic)
        self.k = None  # Dispersion parameter
        
        # Random effects variance components
        self.sigma_a0 = None  # SD of random intercept (NB)
        self.sigma_a1 = None  # SD of random slope (NB)
        self.sigma_a0_tilde = None  # SD of random intercept (logistic, extended only)
        
        # Random effects estimates
        self.random_intercepts_nb = None
        self.random_slopes_nb = None
        self.random_intercepts_logistic = None
        
        self.is_fitted = False
        self.convergence_info = {}
        
    def _logit(self, p: np.ndarray) -> np.ndarray:
        """Logit transformation."""
        p = np.clip(p, 1e-10, 1 - 1e-10)
        return np.log(p / (1 - p))
    
    def _expit(self, x: np.ndarray) -> np.ndarray:
        """Inverse logit (expit) transformation."""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def _nb_logpmf(self, x: np.ndarray, mu: np.ndarray, k: float) -> np.ndarray:
        """Log probability mass function of Negative Binomial."""
        # Using the mean-dispersion parameterization
        # P(X=x) = Gamma(x+k) / (x! Gamma(k)) * (k/(k+mu))^k * (mu/(k+mu))^x
        log_pmf = (gammaln(x + k) - gammaln(x + 1) - gammaln(k) +
                   k * np.log(k / (k + mu)) +
                   x * np.log(mu / (k + mu + 1e-10)))
        return log_pmf
    
    def _zinb_loglik_individual(self, x: np.ndarray, mu: np.ndarray, 
                                 k: float, pi: np.ndarray) -> np.ndarray:
        """Log-likelihood for individual observations."""
        ll = np.zeros_like(x, dtype=float)
        
        zero_mask = x == 0
        nonzero_mask = ~zero_mask
        
        # For zeros: log(pi + (1-pi) * P(X=0|NB))
        if np.any(zero_mask):
            p_nb_zero = (k / (k + mu[zero_mask])) ** k
            p_zero = pi[zero_mask] + (1 - pi[zero_mask]) * p_nb_zero
            ll[zero_mask] = np.log(np.maximum(p_zero, 1e-300))
        
        # For non-zeros: log((1-pi) * P(X=x|NB))
        if np.any(nonzero_mask):
            log_nb = self._nb_logpmf(x[nonzero_mask], mu[nonzero_mask], k)
            ll[nonzero_mask] = np.log(np.maximum(1 - pi[nonzero_mask], 1e-300)) + log_nb
        
        return ll
    
    def fit(self, X: np.ndarray, time: np.ndarray, offset: np.ndarray,
            patient_ids: np.ndarray) -> 'ZINBMixedModel':
        """
        Fit the ZINB Mixed Effects Model using EM-like algorithm.
        
        Parameters
        ----------
        X : np.ndarray
            Observed counts (n_obs,)
        time : np.ndarray
            Time points (n_obs,)
        offset : np.ndarray
            Log of total counts (n_obs,)
        patient_ids : np.ndarray
            Patient identifiers (n_obs,)
            
        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=float)
        time = np.asarray(time, dtype=float)
        offset = np.asarray(offset, dtype=float)
        patient_ids = np.asarray(patient_ids)
        
        unique_patients = np.unique(patient_ids)
        n_patients = len(unique_patients)
        n_obs = len(X)
        
        # Create patient index mapping
        patient_idx = {pid: i for i, pid in enumerate(unique_patients)}
        patient_indices = np.array([patient_idx[pid] for pid in patient_ids])
        
        # Initialize parameters
        self._initialize_params(X, time, offset, patient_indices, n_patients)
        
        # Optimization using pseudo-EM
        prev_ll = -np.inf
        
        for iteration in range(self.max_iter):
            # E-step: Estimate random effects given fixed parameters
            random_effects = self._estimate_random_effects(
                X, time, offset, patient_indices, n_patients
            )
            
            # M-step: Update fixed parameters given random effects
            self._update_fixed_params(X, time, offset, patient_indices, random_effects)
            
            # Calculate log-likelihood
            ll = self._compute_loglik(X, time, offset, patient_indices, random_effects)
            
            if self.verbose and iteration % 10 == 0:
                print(f"Iteration {iteration}: LL = {ll:.4f}")
            
            # Check convergence
            if abs(ll - prev_ll) < self.tol:
                self.convergence_info['converged'] = True
                self.convergence_info['iterations'] = iteration
                break
            
            prev_ll = ll
        else:
            self.convergence_info['converged'] = False
            self.convergence_info['iterations'] = self.max_iter
        
        # Store final random effects
        self.random_intercepts_nb = random_effects['a_i0']
        self.random_slopes_nb = random_effects['a_i1']
        if self.model_type == 'extended':
            self.random_intercepts_logistic = random_effects['a_i0_tilde']
        
        self.convergence_info['loglik'] = ll
        self.is_fitted = True
        
        return self
    
    def _initialize_params(self, X: np.ndarray, time: np.ndarray, 
                           offset: np.ndarray, patient_indices: np.ndarray,
                           n_patients: int):
        """Initialize model parameters."""
        # Estimate proportion of zeros
        prop_zero = np.mean(X == 0)
        
        # Initialize logistic component
        if prop_zero > 0 and prop_zero < 1:
            self.a0_tilde = self._logit(np.array([prop_zero * 0.5]))[0]
        else:
            self.a0_tilde = -2.0
        
        # Initialize NB component using GLM-like initialization
        nonzero_mask = X > 0
        if np.any(nonzero_mask):
            log_counts = np.log(X[nonzero_mask] + 0.5) - offset[nonzero_mask]
            self.a0 = np.mean(log_counts)
            self.a1 = 0.0
        else:
            self.a0 = 0.0
            self.a1 = 0.0
        
        # Initialize dispersion
        self.k = 1.0
        
        # Initialize variance components
        self.sigma_a0 = 0.5
        self.sigma_a1 = 0.5
        self.sigma_a0_tilde = 0.5
    
    def _estimate_random_effects(self, X: np.ndarray, time: np.ndarray,
                                  offset: np.ndarray, patient_indices: np.ndarray,
                                  n_patients: int) -> Dict:
        """
        Estimate random effects for each patient using empirical Bayes.
        """
        random_effects = {
            'a_i0': np.zeros(n_patients),
            'a_i1': np.zeros(n_patients),
            'a_i0_tilde': np.zeros(n_patients)
        }
        
        for i in range(n_patients):
            mask = patient_indices == i
            X_i = X[mask]
            time_i = time[mask]
            offset_i = offset[mask]
            
            # Optimize random effects for this patient
            if self.model_type == 'simplified':
                x0 = [0.0, 0.0]
                bounds = [(-3, 3), (-3, 3)]
                
                def neg_posterior(params):
                    a_i0, a_i1 = params
                    mu = np.exp(offset_i + self.a0 + a_i0 + (self.a1 + a_i1) * time_i)
                    pi = self._expit(np.full_like(mu, self.a0_tilde))
                    
                    ll = np.sum(self._zinb_loglik_individual(X_i, mu, self.k, pi))
                    # Prior
                    prior = (-0.5 * (a_i0 / self.sigma_a0)**2 
                            - 0.5 * (a_i1 / self.sigma_a1)**2)
                    return -(ll + prior)
                
            else:  # extended
                x0 = [0.0, 0.0, 0.0]
                bounds = [(-3, 3), (-3, 3), (-3, 3)]
                
                def neg_posterior(params):
                    a_i0, a_i1, a_i0_tilde = params
                    mu = np.exp(offset_i + self.a0 + a_i0 + (self.a1 + a_i1) * time_i)
                    pi = self._expit(np.full_like(mu, self.a0_tilde + a_i0_tilde))
                    
                    ll = np.sum(self._zinb_loglik_individual(X_i, mu, self.k, pi))
                    # Prior
                    prior = (-0.5 * (a_i0 / self.sigma_a0)**2 
                            - 0.5 * (a_i1 / self.sigma_a1)**2
                            - 0.5 * (a_i0_tilde / self.sigma_a0_tilde)**2)
                    return -(ll + prior)
            
            try:
                result = optimize.minimize(neg_posterior, x0, method='L-BFGS-B', bounds=bounds, options={'ftol': 1e-4}) # 增加 options={'ftol': 1e-4}， 降低内部优化的精度
                
                if self.model_type == 'simplified':
                    random_effects['a_i0'][i] = result.x[0]
                    random_effects['a_i1'][i] = result.x[1]
                else:
                    random_effects['a_i0'][i] = result.x[0]
                    random_effects['a_i1'][i] = result.x[1]
                    random_effects['a_i0_tilde'][i] = result.x[2]
            except:
                pass  # Keep zeros if optimization fails
        
        return random_effects
    
    def _update_fixed_params(self, X: np.ndarray, time: np.ndarray,
                              offset: np.ndarray, patient_indices: np.ndarray,
                              random_effects: Dict):
        """Update fixed effects parameters."""
        n_obs = len(X)
        
        # Calculate current predictions
        a_i0 = random_effects['a_i0'][patient_indices]
        a_i1 = random_effects['a_i1'][patient_indices]
        
        if self.model_type == 'extended':
            a_i0_tilde = random_effects['a_i0_tilde'][patient_indices]
        else:
            a_i0_tilde = np.zeros(n_obs)
        
        # Update fixed effects using weighted regression approach
        def neg_ll(params):
            if self.model_type == 'simplified':
                a0, a1, a0_tilde, log_k = params
            else:
                a0, a1, a0_tilde, log_k = params
            
            k = np.exp(log_k)
            mu = np.exp(offset + a0 + a_i0 + (a1 + a_i1) * time)
            
            if self.model_type == 'simplified':
                pi = self._expit(np.full(n_obs, a0_tilde))
            else:
                pi = self._expit(a0_tilde + a_i0_tilde)
            
            ll = np.sum(self._zinb_loglik_individual(X, mu, k, pi))
            return -ll
        
        x0 = [self.a0, self.a1, self.a0_tilde, np.log(self.k)]
        bounds = [(-10, 10), (-5, 5), (-10, 10), (-5, 5)]
        
        try:
            result = optimize.minimize(neg_ll, x0, method='L-BFGS-B', bounds=bounds)
            self.a0 = result.x[0]
            self.a1 = result.x[1]
            self.a0_tilde = result.x[2]
            self.k = np.exp(result.x[3])
        except:
            pass
        
        # Update variance components
        self.sigma_a0 = max(np.std(random_effects['a_i0']), 0.01)
        self.sigma_a1 = max(np.std(random_effects['a_i1']), 0.01)
        if self.model_type == 'extended':
            self.sigma_a0_tilde = max(np.std(random_effects['a_i0_tilde']), 0.01)
    
    def _compute_loglik(self, X: np.ndarray, time: np.ndarray,
                        offset: np.ndarray, patient_indices: np.ndarray,
                        random_effects: Dict) -> float:
        """Compute marginal log-likelihood."""
        a_i0 = random_effects['a_i0'][patient_indices]
        a_i1 = random_effects['a_i1'][patient_indices]
        
        mu = np.exp(offset + self.a0 + a_i0 + (self.a1 + a_i1) * time)
        
        if self.model_type == 'simplified':
            pi = self._expit(np.full_like(mu, self.a0_tilde))
        else:
            a_i0_tilde = random_effects['a_i0_tilde'][patient_indices]
            pi = self._expit(self.a0_tilde + a_i0_tilde)
        
        ll = np.sum(self._zinb_loglik_individual(X, mu, self.k, pi))
        
        return ll
    
    def get_random_effects(self) -> Dict:
        """
        Get estimated random effects.
        
        Returns
        -------
        Dict
            Dictionary with random intercepts and slopes
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        result = {
            'intercept_nb': self.random_intercepts_nb,
            'slope_nb': self.random_slopes_nb
        }
        
        if self.model_type == 'extended':
            result['intercept_logistic'] = self.random_intercepts_logistic
        
        return result
    
    def get_fixed_effects(self) -> Dict:
        """
        Get estimated fixed effects.
        
        Returns
        -------
        Dict
            Dictionary with fixed effect estimates
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        return {
            'a0': self.a0,
            'a1': self.a1,
            'a0_tilde': self.a0_tilde,
            'k': self.k,
            'sigma_a0': self.sigma_a0,
            'sigma_a1': self.sigma_a1,
            'sigma_a0_tilde': self.sigma_a0_tilde if self.model_type == 'extended' else None
        }
    
    def summary(self) -> str:
        """Return model summary."""
        if not self.is_fitted:
            return "Model not fitted."
        
        lines = [
            "=" * 60,
            f"ZINB Mixed Effects Model ({self.model_type})",
            "=" * 60,
            "",
            "Fixed Effects (NB component):",
            f"  Intercept (a0): {self.a0:.4f}",
            f"  Slope (a1):     {self.a1:.4f}",
            "",
            "Fixed Effects (Logistic component):",
            f"  Intercept (a0_tilde): {self.a0_tilde:.4f}",
            "",
            f"Dispersion (k): {self.k:.4f}",
            "",
            "Variance Components:",
            f"  sigma_a0: {self.sigma_a0:.4f}",
            f"  sigma_a1: {self.sigma_a1:.4f}",
        ]
        
        if self.model_type == 'extended':
            lines.append(f"  sigma_a0_tilde: {self.sigma_a0_tilde:.4f}")
        
        lines.extend([
            "",
            f"Convergence: {'Yes' if self.convergence_info.get('converged', False) else 'No'}",
            f"Iterations: {self.convergence_info.get('iterations', 'N/A')}",
            f"Log-likelihood: {self.convergence_info.get('loglik', 'N/A'):.4f}" 
            if self.convergence_info.get('loglik') else "",
            "=" * 60
        ])
        
        return "\n".join(lines)
