"""
Optimal Weighting Matrix Computation.

This module handles the computation of optimal weighting matrices for the
test statistics, including kernel estimation, regularization (beta selection),
and matrix operations.

Follows Single Responsibility Principle - focused solely on weighting computations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy.linalg import eigh, sqrtm

from .distribution import HybridDistribution
from .statistics import AuxiliaryStatistics
from .estimation import ParameterEstimator


@dataclass
class KernelMatrix:
    """Container for kernel matrix and related computations."""
    kernel: np.ndarray
    integral_operator: np.ndarray
    squared_operator: np.ndarray
    
    @classmethod
    def from_samples(cls, sample_matrix: np.ndarray, n_simulations: int) -> KernelMatrix:
        """Compute kernel matrix from sample matrix.
        
        Args:
            sample_matrix: Matrix of shape (n_samples, moment_order) 
                          where each row is a simulated auxiliary statistic vector.
            n_simulations: Number of simulations S (for scaling).
            
        Returns:
            KernelMatrix with computed operators.
        """
        # Compute covariance-like kernel
        if sample_matrix.ndim == 1:
            sample_matrix = sample_matrix.reshape(-1, 1)
        
        means = np.mean(sample_matrix, axis=0)
        centered = sample_matrix - means
        n = sample_matrix.shape[0]
        
        kernel = (centered.T @ centered) / n
        
        # Scale by (1 + 1/S)
        scaling = 1 + 1 / n_simulations
        integral_operator = scaling * kernel
        squared_operator = integral_operator @ integral_operator
        
        return cls(kernel, integral_operator, squared_operator)


class OptimalWeighting:
    """Computes optimal weighting matrices for hypothesis testing.
    
    This class handles:
    1. Kernel matrix estimation from bootstrap/simulated samples
    2. Beta (regularization parameter) selection via cross-validation
    3. Optimal weight matrix computation
    
    Example:
        >>> weighting = OptimalWeighting(moment_order=4, n_simulations=200)
        >>> kernel = weighting.compute_kernel(psi_samples)
        >>> beta = weighting.select_beta(data, tau, c_values)
        >>> weight_matrix = weighting.compute_optimal_weights(kernel, beta)
    """
    
    def __init__(
        self,
        moment_order: int,
        n_simulations: int,
        n_bootstrap: int = 299,
        epsilon: float = 1e-6
    ):
        """Initialize weighting computer.
        
        Args:
            moment_order: Dimension of auxiliary statistics vector.
            n_simulations: Number of simulations S.
            n_bootstrap: Number of bootstrap replications R.
            epsilon: Minimum eigenvalue threshold for positive definiteness.
        """
        self.moment_order = moment_order
        self.n_simulations = n_simulations
        self.n_bootstrap = n_bootstrap
        self.epsilon = epsilon
    
    def compute_kernel(self, psi_samples: np.ndarray) -> KernelMatrix:
        """Compute kernel matrix from auxiliary statistics samples.
        
        Args:
            psi_samples: Matrix of shape (n_samples, moment_order).
            
        Returns:
            KernelMatrix containing kernel and derived operators.
        """
        return KernelMatrix.from_samples(psi_samples, self.n_simulations)
    
    def compute_optimal_weights(
        self,
        kernel: KernelMatrix,
        beta: float,
        use_sqrt: bool = True
    ) -> np.ndarray:
        """Compute optimal weighting matrix given kernel and beta.
        
        Args:
            kernel: KernelMatrix from compute_kernel().
            beta: Regularization parameter.
            use_sqrt: Whether to use matrix square root (as in original code).
            
        Returns:
            Optimal weighting matrix.
        """
        d = self.moment_order
        
        # Regularized pseudo-inverse
        regularized = kernel.squared_operator + beta * np.eye(d)
        pinv = np.linalg.pinv(regularized)
        
        # Compute optimal weight
        weight = pinv @ kernel.integral_operator
        
        if use_sqrt:
            # Apply matrix square root
            weight_sqrt_result = sqrtm(weight)
            # sqrtm returns 2D array - cast properly
            weight_sqrt = np.asarray(weight_sqrt_result)
            # Ensure real (sqrtm can return complex for near-singular matrices)
            if np.iscomplexobj(weight_sqrt):
                weight = np.real(weight_sqrt)
            else:
                weight = weight_sqrt
        
        # Ensure positive definiteness
        weight = self._ensure_positive_definite(weight)
        
        return weight
    
    def _ensure_positive_definite(self, matrix: np.ndarray) -> np.ndarray:
        """Ensure matrix is positive definite.
        
        Args:
            matrix: Input matrix.
            
        Returns:
            Positive definite version of matrix.
        """
        # Make symmetric
        matrix = (matrix + matrix.T) / 2
        
        # Eigenvalue decomposition
        eigvals, eigvecs = eigh(matrix)
        
        # Shift negative eigenvalues
        eigvals[eigvals < self.epsilon] = self.epsilon
        
        # Reconstruct
        return eigvecs @ np.diag(eigvals) @ eigvecs.T
    
    def select_beta(
        self,
        data: np.ndarray,
        tau: float,
        c_values: np.ndarray,
        tau_grid: np.ndarray,
        seed: int = 1234,
        verbose: bool = False
    ) -> Tuple[float, Optional[dict]]:
        """Select optimal beta via cross-validation.
        
        Args:
            data: Original data array.
            tau: Estimated tau threshold.
            c_values: Candidate c values (beta = c / N^(1/3)).
            tau_grid: Percentile grid for tau evaluation.
            seed: Random seed.
            verbose: Whether to return diagnostic info.
            
        Returns:
            Tuple of (best_beta, diagnostics_dict or None).
        """
        # Save random state for restoration
        saved_state = np.random.get_state()
        
        try:
            np.random.seed(seed + 9999)
            
            n = len(data)
            estimator = ParameterEstimator()
            
            # Get parameters at tau
            params = estimator.estimate(data, tau)
            dist = HybridDistribution(params)
            
            # Generate synthetic data for cross-validation
            n_below = int(np.sum(data < tau))
            n_above = n - n_below
            
            data_below = dist.generate(n_below, seed=seed + 1000)
            data_above = dist.generate(n_above, seed=seed + 2000)
            
            # Train/test split (2/3 - 1/3)
            train_below = data_below[:int(2 * n_below / 3)]
            train_above = data_above[:int(2 * n_above / 3)]
            test_below = data_below[int(2 * n_below / 3):]
            test_above = data_above[int(2 * n_above / 3):]
            
            train_data = np.concatenate([train_below, train_above])
            test_data = np.concatenate([test_below, test_above])
            
            train_size = len(train_data)
            test_size = len(test_data)
            
            # Find tau for training data
            tau_values_train = np.percentile(train_data, tau_grid)
            train_tau = self._find_best_tau(train_data, tau_values_train)
            if train_tau is None:
                train_tau = tau
            
            # Estimate parameters on training data
            train_params = estimator.estimate(train_data, train_tau)
            train_dist = HybridDistribution(train_params)
            
            # Pre-compute simulated statistics for training (warm up the generator)
            for s in range(self.n_simulations):
                _ = AuxiliaryStatistics(train_dist.generate(train_size, seed=seed + 3000 + s))
            
            # Pre-compute test statistics
            psi_test = AuxiliaryStatistics(test_data).get_vector(self.moment_order)
            
            psi_s_test = np.array([
                AuxiliaryStatistics(train_dist.generate(test_size, seed=seed + 5000 + s))
                .get_vector(self.moment_order)
                for s in range(self.n_simulations)
            ])
            psi_bar_test = np.mean(psi_s_test, axis=0)
            z_test = psi_test - psi_bar_test
            
            psi_r_test = np.array([
                AuxiliaryStatistics(dist.generate(test_size, seed=seed + 6000 + r))
                .get_vector(self.moment_order)
                for r in range(self.n_bootstrap)
            ])
            
            kernel_test = self.compute_kernel(psi_r_test - psi_bar_test)
            
            # Evaluate each c value
            best_beta = None
            min_norm = float('inf')
            diagnostics = {'betas': [], 'norms': []}
            
            for c in c_values:
                beta = c / (n ** (1 / 3))
                
                # Compute optimal weights for test set
                weight_test = self.compute_optimal_weights(kernel_test, beta)
                
                # Compute norm criterion
                norm_val = np.linalg.norm(weight_test @ z_test)
                
                diagnostics['betas'].append(beta)
                diagnostics['norms'].append(norm_val)
                
                if norm_val < min_norm:
                    min_norm = norm_val
                    best_beta = beta
            
            if best_beta is None:
                best_beta = c_values[0] / (n ** (1 / 3))
            
            return (best_beta, diagnostics) if verbose else (best_beta, None)
            
        finally:
            np.random.set_state(saved_state)
    
    def _find_best_tau(
        self,
        data: np.ndarray,
        tau_values: np.ndarray,
        n_sims: int = 200
    ) -> Optional[float]:
        """Find best tau by minimizing auxiliary statistic discrepancy."""
        best_tau = None
        min_q = float('inf')
        
        estimator = ParameterEstimator()
        
        for tau in tau_values:
            try:
                params = estimator.estimate(data, tau)
                dist = HybridDistribution(params)
                
                psi_obs = AuxiliaryStatistics(data).get(self.moment_order)
                
                psi_sims = [
                    AuxiliaryStatistics(dist.generate(len(data))).get(self.moment_order)
                    for _ in range(n_sims)
                ]
                
                psi_mean = np.mean(psi_sims)
                q = (psi_obs - psi_mean) ** 2
                
                if q < min_q:
                    min_q = q
                    best_tau = tau
                    
            except Exception:
                continue
        
        return best_tau
