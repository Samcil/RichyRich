"""
Configuration dataclasses for the ESS package.

This module contains all configuration objects following the Single Responsibility
Principle - each class handles one aspect of configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np


@dataclass(frozen=True)
class DistributionParams:
    """Parameters for the hybrid lognormal-Pareto distribution.
    
    Attributes:
        mu: Mean of the log-normal component (log-space).
        sigma: Standard deviation of the log-normal component (log-space).
        alpha: Shape parameter of the Pareto tail.
        tau: Threshold separating lognormal body from Pareto tail.
        tau_percentile: Percentile at which tau occurs (0-1 scale).
    """
    mu: float
    sigma: float
    alpha: float
    tau: float
    tau_percentile: float = 0.82
    
    def __post_init__(self) -> None:
        if self.sigma <= 0:
            raise ValueError(f"sigma must be positive, got {self.sigma}")
        if self.alpha <= 0:
            raise ValueError(f"alpha must be positive, got {self.alpha}")
        if not 0 < self.tau_percentile < 1:
            raise ValueError(f"tau_percentile must be in (0, 1), got {self.tau_percentile}")
    
    def with_tau(self, new_tau: float, new_percentile: Optional[float] = None) -> DistributionParams:
        """Create a copy with a different tau value."""
        return DistributionParams(
            mu=self.mu,
            sigma=self.sigma,
            alpha=self.alpha,
            tau=new_tau,
            tau_percentile=new_percentile if new_percentile is not None else self.tau_percentile,
        )


@dataclass
class AnalysisConfig:
    """Configuration for empirical size analysis.
    
    This is the main configuration object that controls all aspects of the analysis.
    Default values are sensible for most use cases.
    
    Attributes:
        orders: List of moment orders to analyze (e.g., [4, 8, 16]).
        n_monte_carlo: Number of Monte Carlo repetitions (M).
        n_simulations: Number of simulated auxiliary statistics (S).
        n_bootstrap: Number of bootstrap replications (R/B).
        significance_level: Alpha level for hypothesis testing.
        tau_percentile_range: Range of percentiles to search for optimal tau.
        regularization_candidates: Candidate c values for beta selection.
        seed: Random seed for reproducibility.
        n_jobs: Number of parallel jobs (-1 for all CPUs).
        verbose: Whether to print progress information.
        use_progress_bar: Whether to show progress bars (requires rich).
    """
    orders: List[int] = field(default_factory=lambda: [4])
    n_monte_carlo: int = 1
    n_simulations: int = 200
    n_bootstrap: int = 299
    significance_level: float = 0.05
    tau_percentile_range: tuple[int, int] = (70, 90)
    regularization_candidates: Optional[np.ndarray] = None
    seed: int = 1234
    n_jobs: int = -1
    verbose: bool = True
    use_progress_bar: bool = True
    
    def __post_init__(self) -> None:
        # Ensure orders is a list
        if not isinstance(self.orders, list):
            self.orders = list(self.orders) if hasattr(self.orders, '__iter__') else [self.orders]
        
        # Set default regularization candidates if not provided
        if self.regularization_candidates is None:
            base_c = np.logspace(1, -7, num=20)
            self.regularization_candidates = np.concatenate(([50, 40, 30, 20, 15, 10], base_c))
    
    @property
    def tau_grid(self) -> np.ndarray:
        """Generate the tau percentile grid."""
        return np.arange(self.tau_percentile_range[0], self.tau_percentile_range[1] + 1, 1)
    
    def get_effective_n_jobs(self) -> int:
        """Get the effective number of parallel jobs."""
        import os
        if self.n_jobs == -1:
            return max(1, (os.cpu_count() or 1) - 1)
        return max(1, self.n_jobs)
