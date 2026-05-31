"""
Stage 2 Regression Models for Two-Stage Mixed Effects Analysis

Based on Wang, Reyes-Gibby & Shete (2021) Statistics in Biosciences
"""

import numpy as np
from scipy import stats
from typing import Tuple, Optional, Dict
import warnings

from ..utils.statistics import kaplan_meier_weights, weighted_least_squares, jackknife_se


class LinearRegressionStage2:
    """
    Linear regression model for continuous outcomes (Stage 2).
    
    Model: Y_i = beta_0 + beta_1 * a_i0 + beta_2 * a_i1 + [beta_3 * a_i0_tilde] + gamma'Z_i + epsilon_i
    
    Where a_i0, a_i1 are random effects from Stage 1 (NB component),
    and a_i0_tilde is the random intercept from Stage 1 (logistic component, extended model only).
    """
    
    def __init__(self, use_jackknife: bool = True):
        """
        Initialize linear regression model.
        
        Parameters
        ----------
        use_jackknife : bool
            Whether to use Jackknife for SE estimation
        """
        self.use_jackknife = use_jackknife
        self.beta = None
        self.se = None
        self.residuals = None
        self.sigma2 = None
        self.is_fitted = False
        self.n_params = None
        
    def fit(self, Y: np.ndarray, random_intercept_nb: np.ndarray,
            random_slope_nb: np.ndarray, 
            random_intercept_logistic: Optional[np.ndarray] = None,
            covariates: Optional[np.ndarray] = None) -> 'LinearRegressionStage2':
        """
        Fit linear regression model.
        
        Parameters
        ----------
        Y : np.ndarray
            Continuous outcome (n,)
        random_intercept_nb : np.ndarray
            Random intercepts from NB component (n,)
        random_slope_nb : np.ndarray
            Random slopes from NB component (n,)
        random_intercept_logistic : np.ndarray, optional
            Random intercepts from logistic component (n,)
        covariates : np.ndarray, optional
            Additional covariates (n, p)
            
        Returns
        -------
        self
        """
        n = len(Y)
        
        # Build design matrix
        X_list = [np.ones(n), random_intercept_nb, random_slope_nb]
        
        if random_intercept_logistic is not None:
            X_list.append(random_intercept_logistic)
        
        if covariates is not None:
            if covariates.ndim == 1:
                covariates = covariates.reshape(-1, 1)
            for j in range(covariates.shape[1]):
                X_list.append(covariates[:, j])
        
        X = np.column_stack(X_list)
        self.n_params = X.shape[1]
        
        # Fit OLS
        self.beta, self.se = self._fit_ols(X, Y)
        
        # Residuals and variance
        self.residuals = Y - X @ self.beta
        self.sigma2 = np.sum(self.residuals**2) / (n - self.n_params)
        
        # Jackknife SE if requested
        if self.use_jackknife:
            self.se = self._jackknife_se(Y, random_intercept_nb, random_slope_nb,
                                         random_intercept_logistic, covariates)
        
        self.is_fitted = True
        return self
    
    def _fit_ols(self, X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fit ordinary least squares."""
        n, p = X.shape
        
        try:
            beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        except:
            beta = np.zeros(p)
        
        # Calculate SE
        residuals = Y - X @ beta
        sigma2 = np.sum(residuals**2) / (n - p)
        
        try:
            var_beta = sigma2 * np.linalg.inv(X.T @ X)
            se = np.sqrt(np.diag(var_beta))
        except:
            se = np.full(p, np.nan)
        
        return beta, se
    
    def _jackknife_se(self, Y: np.ndarray, random_intercept_nb: np.ndarray,
                      random_slope_nb: np.ndarray,
                      random_intercept_logistic: Optional[np.ndarray],
                      covariates: Optional[np.ndarray]) -> np.ndarray:
        """Calculate Jackknife standard errors."""
        n = len(Y)
        jackknife_estimates = []
        
        for i in range(n):
            # Leave one out
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            
            Y_loo = Y[mask]
            ri_nb_loo = random_intercept_nb[mask]
            rs_nb_loo = random_slope_nb[mask]
            
            # Build design matrix
            X_list = [np.ones(n-1), ri_nb_loo, rs_nb_loo]
            
            if random_intercept_logistic is not None:
                X_list.append(random_intercept_logistic[mask])
            
            if covariates is not None:
                cov_loo = covariates[mask] if covariates.ndim > 1 else covariates[mask].reshape(-1, 1)
                for j in range(cov_loo.shape[1] if cov_loo.ndim > 1 else 1):
                    X_list.append(cov_loo[:, j] if cov_loo.ndim > 1 else cov_loo)
            
            X_loo = np.column_stack(X_list)
            
            try:
                beta_loo = np.linalg.lstsq(X_loo, Y_loo, rcond=None)[0]
                jackknife_estimates.append(beta_loo)
            except:
                pass
        
        if len(jackknife_estimates) > 0:
            jackknife_estimates = np.array(jackknife_estimates)
            return jackknife_se(jackknife_estimates)
        else:
            return self.se
    
    def predict(self, random_intercept_nb: np.ndarray,
                random_slope_nb: np.ndarray,
                random_intercept_logistic: Optional[np.ndarray] = None,
                covariates: Optional[np.ndarray] = None) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model not fitted.")
        
        n = len(random_intercept_nb)
        X_list = [np.ones(n), random_intercept_nb, random_slope_nb]
        
        if random_intercept_logistic is not None:
            X_list.append(random_intercept_logistic)
        
        if covariates is not None:
            if covariates.ndim == 1:
                covariates = covariates.reshape(-1, 1)
            for j in range(covariates.shape[1]):
                X_list.append(covariates[:, j])
        
        X = np.column_stack(X_list)
        return X @ self.beta
    
    def get_coefficients(self) -> Dict:
        """Get estimated coefficients and standard errors."""
        if not self.is_fitted:
            raise ValueError("Model not fitted.")
        
        result = {
            'beta_0': (self.beta[0], self.se[0]),
            'beta_1': (self.beta[1], self.se[1]),
            'beta_2': (self.beta[2], self.se[2])
        }
        
        idx = 3
        if self.n_params > 3:
            # Check if we have logistic random effect
            result['beta_3'] = (self.beta[3], self.se[3])
            idx = 4
        
        # Additional covariates
        for j in range(idx, self.n_params):
            result[f'gamma_{j-idx+1}'] = (self.beta[j], self.se[j])
        
        return result
    
    def summary(self) -> str:
        """Return model summary."""
        if not self.is_fitted:
            return "Model not fitted."
        
        lines = [
            "=" * 60,
            "Linear Regression (Stage 2)",
            "=" * 60,
            "",
            "Coefficients:",
            f"{'Parameter':<15} {'Estimate':>12} {'Std. Error':>12} {'t-value':>10} {'p-value':>10}",
            "-" * 60
        ]
        
        coefs = self.get_coefficients()
        for name, (est, se) in coefs.items():
            t_val = est / se if se > 0 else np.nan
            p_val = 2 * (1 - stats.t.cdf(abs(t_val), df=max(1, len(self.residuals) - self.n_params)))
            lines.append(f"{name:<15} {est:>12.4f} {se:>12.4f} {t_val:>10.3f} {p_val:>10.4f}")
        
        lines.extend([
            "",
            f"Residual Std. Error: {np.sqrt(self.sigma2):.4f}",
            "=" * 60
        ])
        
        return "\n".join(lines)


class SemiparametricAFTStage2:
    """
    Semiparametric Accelerated Failure Time (AFT) Model for time-to-event outcomes.
    
    Model: log(E_i) = beta_0 + beta_1 * a_i0 + beta_2 * a_i1 + [beta_3 * a_i0_tilde] + gamma'Z_i + epsilon_i
    
    Uses weighted least squares with Kaplan-Meier weights to handle censoring.
    """
    
    def __init__(self, use_jackknife: bool = True):
        """
        Initialize AFT model.
        
        Parameters
        ----------
        use_jackknife : bool
            Whether to use Jackknife for SE estimation
        """
        self.use_jackknife = use_jackknife
        self.theta = None  # All regression coefficients
        self.se = None
        self.is_fitted = False
        self.n_params = None
        
    def fit(self, time: np.ndarray, event: np.ndarray,
            random_intercept_nb: np.ndarray,
            random_slope_nb: np.ndarray,
            random_intercept_logistic: Optional[np.ndarray] = None,
            covariates: Optional[np.ndarray] = None) -> 'SemiparametricAFTStage2':
        """
        Fit semiparametric AFT model using weighted least squares.
        
        Parameters
        ----------
        time : np.ndarray
            Observed time (n,)
        event : np.ndarray
            Event indicator, 1=event, 0=censored (n,)
        random_intercept_nb : np.ndarray
            Random intercepts from NB component (n,)
        random_slope_nb : np.ndarray
            Random slopes from NB component (n,)
        random_intercept_logistic : np.ndarray, optional
            Random intercepts from logistic component (n,)
        covariates : np.ndarray, optional
            Additional covariates (n, p)
            
        Returns
        -------
        self
        """
        n = len(time)
        
        # Build design matrix W
        W_list = [np.ones(n), random_intercept_nb, random_slope_nb]
        
        if random_intercept_logistic is not None:
            W_list.append(random_intercept_logistic)
        
        if covariates is not None:
            if covariates.ndim == 1:
                covariates = covariates.reshape(-1, 1)
            for j in range(covariates.shape[1]):
                W_list.append(covariates[:, j])
        
        W = np.column_stack(W_list)
        self.n_params = W.shape[1]
        
        # Log of observed time
        log_time = np.log(np.maximum(time, 1e-10))
        
        # Get Kaplan-Meier weights for censoring
        G_hat = kaplan_meier_weights(time, event)
        
        # Weights: delta_i / G(Y_i)
        weights = event / np.maximum(G_hat, 1e-10)
        
        # Weighted least squares
        # theta = (sum delta_i * W_i * W_i' / G(Y_i))^{-1} * sum delta_i * W_i * log(Y_i) / G(Y_i)
        self.theta, self.se = weighted_least_squares(W, log_time, weights)
        
        # Jackknife SE if requested
        if self.use_jackknife:
            self.se = self._jackknife_se(time, event, random_intercept_nb, random_slope_nb,
                                         random_intercept_logistic, covariates)
        
        self.is_fitted = True
        return self
    
    def _jackknife_se(self, time: np.ndarray, event: np.ndarray,
                      random_intercept_nb: np.ndarray,
                      random_slope_nb: np.ndarray,
                      random_intercept_logistic: Optional[np.ndarray],
                      covariates: Optional[np.ndarray]) -> np.ndarray:
        """Calculate Jackknife standard errors."""
        n = len(time)
        jackknife_estimates = []
        
        for i in range(n):
            # Leave one out
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            
            time_loo = time[mask]
            event_loo = event[mask]
            ri_nb_loo = random_intercept_nb[mask]
            rs_nb_loo = random_slope_nb[mask]
            
            # Build design matrix
            W_list = [np.ones(n-1), ri_nb_loo, rs_nb_loo]
            
            if random_intercept_logistic is not None:
                W_list.append(random_intercept_logistic[mask])
            
            if covariates is not None:
                cov_loo = covariates[mask] if covariates.ndim > 1 else covariates[mask].reshape(-1, 1)
                for j in range(cov_loo.shape[1] if cov_loo.ndim > 1 else 1):
                    W_list.append(cov_loo[:, j] if cov_loo.ndim > 1 else cov_loo)
            
            W_loo = np.column_stack(W_list)
            
            # Calculate weights
            log_time_loo = np.log(np.maximum(time_loo, 1e-10))
            G_hat_loo = kaplan_meier_weights(time_loo, event_loo)
            weights_loo = event_loo / np.maximum(G_hat_loo, 1e-10)
            
            try:
                theta_loo, _ = weighted_least_squares(W_loo, log_time_loo, weights_loo)
                jackknife_estimates.append(theta_loo)
            except:
                pass
        
        if len(jackknife_estimates) > 0:
            jackknife_estimates = np.array(jackknife_estimates)
            return jackknife_se(jackknife_estimates)
        else:
            return self.se
    
    def get_coefficients(self) -> Dict:
        """Get estimated coefficients and standard errors."""
        if not self.is_fitted:
            raise ValueError("Model not fitted.")
        
        result = {
            'beta_0': (self.theta[0], self.se[0]),
            'beta_1': (self.theta[1], self.se[1]),
            'beta_2': (self.theta[2], self.se[2])
        }
        
        idx = 3
        if self.n_params > 3:
            result['beta_3'] = (self.theta[3], self.se[3])
            idx = 4
        
        # Additional covariates
        for j in range(idx, self.n_params):
            result[f'gamma_{j-idx+1}'] = (self.theta[j], self.se[j])
        
        return result
    
    def summary(self) -> str:
        """Return model summary."""
        if not self.is_fitted:
            return "Model not fitted."
        
        lines = [
            "=" * 60,
            "Semiparametric AFT Model (Stage 2)",
            "=" * 60,
            "",
            "Coefficients:",
            f"{'Parameter':<15} {'Estimate':>12} {'Std. Error':>12} {'z-value':>10} {'p-value':>10}",
            "-" * 60
        ]
        
        coefs = self.get_coefficients()
        for name, (est, se) in coefs.items():
            z_val = est / se if se > 0 else np.nan
            p_val = 2 * (1 - stats.norm.cdf(abs(z_val)))
            lines.append(f"{name:<15} {est:>12.4f} {se:>12.4f} {z_val:>10.3f} {p_val:>10.4f}")
        
        lines.append("=" * 60)
        
        return "\n".join(lines)
