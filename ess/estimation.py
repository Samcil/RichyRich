"""
Parameter Estimation for Hybrid Distributions.

This module provides methods for estimating the parameters (mu, sigma, alpha)
of the hybrid lognormal-Pareto distribution from data.

Follows Open/Closed Principle - new estimation methods can be added without
modifying existing code.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import Tuple, Optional, Protocol
import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf

from .config import DistributionParams


class AlphaEstimationMethod(Enum):
    """Available methods for estimating the Pareto alpha parameter."""
    MLE = auto()
    MLE_ROBUST = auto()
    HILL = auto()
    METHOD_OF_MOMENTS = auto()
    COMBINED = auto()


class AlphaEstimator(Protocol):
    """Protocol for alpha estimation strategies."""
    
    def estimate(self, data: np.ndarray, tau: float) -> float:
        """Estimate alpha from tail data."""
        ...


class MLEAlphaEstimator:
    """Maximum Likelihood Estimation for Pareto alpha."""
    
    def estimate(self, data: np.ndarray, tau: float) -> float:
        """Estimate alpha using MLE."""
        if len(data) == 0:
            return np.nan
        log_ratios = np.log(data / tau)
        return len(log_ratios) / np.sum(log_ratios)


class RobustMLEAlphaEstimator:
    """Robust MLE with outlier filtering."""
    
    def estimate(self, data: np.ndarray, tau: float) -> float:
        """Estimate alpha using robust MLE with MAD-based outlier removal."""
        if len(data) == 0:
            return np.nan
        
        log_ratios = np.log(data / tau)
        log_ratios = log_ratios[log_ratios < 20]  # Remove extreme values
        
        if len(log_ratios) == 0:
            return np.nan
        
        # MAD-based outlier detection
        median_log = np.median(log_ratios)
        mad = np.median(np.abs(log_ratios - median_log))
        threshold = 3 * mad
        
        robust_ratios = log_ratios[np.abs(log_ratios - median_log) <= threshold]
        
        if len(robust_ratios) < 3:
            robust_ratios = log_ratios
        
        return float(len(robust_ratios) / np.sum(robust_ratios))


class HillAlphaEstimator:
    """Hill estimator with bias correction."""
    
    def estimate(self, data: np.ndarray, tau: float) -> float:
        """Estimate alpha using bias-corrected Hill estimator."""
        if len(data) == 0:
            return np.nan
        
        log_ratios = np.log(data / tau)
        n = len(log_ratios)
        
        if n == 0 or np.mean(log_ratios) == 0:
            return np.nan
        
        alpha_hill = 1.0 / np.mean(log_ratios)
        
        # Bias correction
        bias_correction = 1 - 1 / (2 * n) + 1 / (12 * n ** 2)
        return float(alpha_hill * bias_correction)


class MoMAlphaEstimator:
    """Method of Moments estimator."""
    
    def estimate(self, data: np.ndarray, tau: float) -> float:
        """Estimate alpha using method of moments."""
        if len(data) == 0:
            return np.nan
        
        ratios = data / tau
        sample_mean = np.mean(ratios)
        n = len(data)
        
        if sample_mean <= 1:
            # Fall back to MLE
            return len(data) / np.sum(np.log(ratios))
        
        alpha_mom = sample_mean / (sample_mean - 1)
        
        # Bias correction
        bias_factor = (n - 1) / (n - 2) if n > 2 else 1.0
        return float(alpha_mom * bias_factor)


class CombinedAlphaEstimator:
    """Weighted combination of multiple estimators."""
    
    def __init__(self, weights: Optional[Tuple[float, float, float]] = None):
        """Initialize with optional custom weights for (MLE, Hill, MoM)."""
        self.weights = weights or (0.5, 0.3, 0.2)
        self._mle = RobustMLEAlphaEstimator()
        self._hill = HillAlphaEstimator()
        self._mom = MoMAlphaEstimator()
    
    def estimate(self, data: np.ndarray, tau: float) -> float:
        """Estimate alpha as weighted average of multiple methods."""
        estimates = []
        weights = []
        
        alpha_mle = self._mle.estimate(data, tau)
        if not np.isnan(alpha_mle) and alpha_mle > 0:
            estimates.append(alpha_mle)
            weights.append(self.weights[0])
        
        alpha_hill = self._hill.estimate(data, tau)
        if not np.isnan(alpha_hill) and alpha_hill > 0:
            estimates.append(alpha_hill)
            weights.append(self.weights[1])
        
        alpha_mom = self._mom.estimate(data, tau)
        if not np.isnan(alpha_mom) and 1 < alpha_mom < 20:
            estimates.append(alpha_mom)
            weights.append(self.weights[2])
        
        if not estimates:
            return np.nan
        
        # Normalize weights and compute weighted average
        weights = np.array(weights)
        weights = weights / weights.sum()
        return np.average(estimates, weights=weights)


class ParameterEstimator:
    """Estimates all parameters of the hybrid distribution.
    
    This class provides a unified interface for estimating the parameters
    (mu, sigma, alpha) of a hybrid lognormal-Pareto distribution given
    a threshold tau.
    
    Example:
        >>> estimator = ParameterEstimator()
        >>> params = estimator.estimate(data, tau=32000)
        >>> print(f"mu={params.mu:.2f}, sigma={params.sigma:.2f}, alpha={params.alpha:.2f}")
    """
    
    # Registry of alpha estimation methods
    ALPHA_ESTIMATORS = {
        AlphaEstimationMethod.MLE: MLEAlphaEstimator,
        AlphaEstimationMethod.MLE_ROBUST: RobustMLEAlphaEstimator,
        AlphaEstimationMethod.HILL: HillAlphaEstimator,
        AlphaEstimationMethod.METHOD_OF_MOMENTS: MoMAlphaEstimator,
        AlphaEstimationMethod.COMBINED: CombinedAlphaEstimator,
    }
    
    def __init__(self, alpha_method: AlphaEstimationMethod = AlphaEstimationMethod.COMBINED):
        """Initialize with specified alpha estimation method.
        
        Args:
            alpha_method: Method to use for alpha estimation.
        """
        self.alpha_method = alpha_method
        self._alpha_estimator = self.ALPHA_ESTIMATORS[alpha_method]()
    
    def estimate(
        self, 
        data: np.ndarray, 
        tau: float,
        tau_percentile: Optional[float] = None
    ) -> DistributionParams:
        """Estimate all distribution parameters given tau.
        
        Args:
            data: Observed data array.
            tau: Threshold value separating lognormal from Pareto.
            tau_percentile: Optional percentile for tau (computed if not provided).
            
        Returns:
            DistributionParams with estimated mu, sigma, alpha.
        """
        data = np.asarray(data, dtype=np.float64)
        
        below_tau = data[data < tau]
        above_tau = data[data >= tau]
        
        if len(below_tau) == 0 or len(above_tau) == 0:
            raise ValueError(
                f"Invalid tau={tau}: no data {'below' if len(below_tau) == 0 else 'above'} threshold"
            )
        
        # Estimate lognormal parameters (mu, sigma^2) for truncated distribution
        mu_hat, sigma2_hat = self._estimate_truncated_lognormal(below_tau, tau)
        
        # Estimate Pareto alpha
        alpha_hat = self._alpha_estimator.estimate(above_tau, tau)
        
        # Compute tau percentile if not provided
        if tau_percentile is None:
            tau_percentile = float(np.mean(data < tau))
        
        return DistributionParams(
            mu=mu_hat,
            sigma=np.sqrt(sigma2_hat),
            alpha=alpha_hat,
            tau=tau,
            tau_percentile=tau_percentile,
        )
    
    def estimate_raw(
        self,
        data: np.ndarray,
        tau: float
    ) -> Tuple[float, float, float]:
        """Estimate parameters and return as tuple (mu, sigma^2, alpha).
        
        This is a convenience method that returns the variance (sigma^2) 
        instead of standard deviation.
        
        Args:
            data: Observed data array.
            tau: Threshold value.
            
        Returns:
            Tuple of (mu, sigma^2, alpha).
        """
        params = self.estimate(data, tau)
        return params.mu, params.sigma ** 2, params.alpha
    
    def _estimate_truncated_lognormal(
        self, 
        below_tau: np.ndarray, 
        tau: float
    ) -> Tuple[float, float]:
        """Estimate mu and sigma^2 for truncated lognormal via MLE.
        
        Args:
            below_tau: Data below the threshold.
            tau: Threshold value.
            
        Returns:
            Tuple of (mu_hat, sigma2_hat).
        """
        log_data = np.log(below_tau)
        
        # Initial estimates (method of moments)
        mu_init = np.mean(log_data)
        sigma2_init = np.var(log_data, ddof=1)
        
        def neg_log_likelihood(theta: np.ndarray) -> float:
            """Negative log-likelihood for truncated lognormal."""
            mu, sigma2 = theta
            if sigma2 <= 0:
                return np.inf
            
            sigma = math.sqrt(sigma2)
            n = len(log_data)
            
            # Log-likelihood of lognormal
            ll = -0.5 * np.sum((log_data - mu) ** 2 / sigma2)
            ll -= n * np.log(sigma)
            ll -= 0.5 * n * math.log(2 * math.pi)
            
            # Truncation correction
            z = (math.log(tau) - mu) / sigma
            truncation_prob = 0.5 * (1 + erf(z / math.sqrt(2)))
            
            if truncation_prob <= 0:
                return np.inf
            
            ll -= n * math.log(truncation_prob)
            
            return -ll
        
        # Optimize
        try:
            result = minimize(
                neg_log_likelihood,
                x0=[mu_init, sigma2_init],
                method='L-BFGS-B',
                bounds=[(-np.inf, np.inf), (1e-12, None)]
            )
            if result.success:
                return result.x[0], result.x[1]
        except Exception:
            pass
        
        # Fall back to moment estimates
        return float(mu_init), float(sigma2_init)


def estimate_parameters(
    data: np.ndarray,
    tau: float,
    method: AlphaEstimationMethod = AlphaEstimationMethod.COMBINED
) -> DistributionParams:
    """Convenience function for parameter estimation.
    
    Args:
        data: Observed data array.
        tau: Threshold value.
        method: Alpha estimation method.
        
    Returns:
        Estimated distribution parameters.
    """
    estimator = ParameterEstimator(alpha_method=method)
    return estimator.estimate(data, tau)
