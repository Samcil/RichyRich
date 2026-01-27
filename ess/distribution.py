"""
Hybrid Lognormal-Pareto Distribution.

This module implements the hybrid distribution model where:
- Below threshold tau: Lognormal distribution
- Above threshold tau: Pareto distribution

Follows the Single Responsibility Principle - only handles distribution sampling.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
from numpy.random import Generator, default_rng

from .config import DistributionParams


class HybridDistribution:
    """Generator for hybrid lognormal-Pareto distributions.
    
    This class provides methods to generate samples from a composite distribution
    where values below a threshold follow a truncated lognormal distribution,
    and values above follow a Pareto distribution.
    
    Example:
        >>> params = DistributionParams(mu=9.0, sigma=1.08, alpha=3.05, tau=32000)
        >>> dist = HybridDistribution(params)
        >>> sample = dist.generate(n=1000, seed=42)
    """
    
    def __init__(self, params: DistributionParams):
        """Initialize with distribution parameters.
        
        Args:
            params: Distribution parameters (mu, sigma, alpha, tau).
        """
        self.params = params
    
    def generate(
        self, 
        n: int, 
        seed: Optional[int] = None,
        rng: Optional[Generator] = None
    ) -> np.ndarray:
        """Generate n samples from the hybrid distribution.
        
        Args:
            n: Number of samples to generate.
            seed: Random seed (ignored if rng is provided).
            rng: NumPy random generator (takes precedence over seed).
            
        Returns:
            Array of n samples from the hybrid distribution.
        """
        if rng is None:
            rng = default_rng(seed)
        
        # Determine split between lognormal and Pareto components
        n_below = int(np.floor(self.params.tau_percentile * n))
        n_above = n - n_below
        
        # Generate lognormal samples (truncated at tau)
        below_samples = self._generate_truncated_lognormal(n_below, rng)
        
        # Generate Pareto samples (starting at tau)
        above_samples = self._generate_pareto_tail(n_above, rng)
        
        # Combine and shuffle
        samples = np.concatenate([below_samples, above_samples])
        
        # Enforce exact percentile at tau for consistency
        samples = self._enforce_tau_percentile(samples, rng)
        
        return samples
    
    def _generate_truncated_lognormal(self, n: int, rng: Generator) -> np.ndarray:
        """Generate lognormal samples truncated at tau."""
        if n == 0:
            return np.array([])
        
        samples = []
        max_attempts = 50
        attempt = 0
        
        while len(samples) < n and attempt < max_attempts:
            # Over-sample to account for truncation
            batch_size = max(10 * n, 10000)
            candidates = np.exp(rng.normal(self.params.mu, self.params.sigma, batch_size))
            valid = candidates[candidates < self.params.tau]
            
            needed = n - len(samples)
            samples.extend(valid[:needed].tolist())
            attempt += 1
        
        # Fill any remaining with values just below tau
        if len(samples) < n:
            remaining = n - len(samples)
            fill = self.params.tau - rng.uniform(1e-4, 1e-2, remaining)
            samples.extend(fill.tolist())
        
        return np.array(samples[:n])
    
    def _generate_pareto_tail(self, n: int, rng: Generator) -> np.ndarray:
        """Generate Pareto samples with minimum value tau."""
        if n == 0:
            return np.array([])
        
        # Pareto: X = tau / U^(1/alpha) where U ~ Uniform(0, 1)
        u = rng.uniform(size=n)
        samples = self.params.tau / (u ** (1.0 / self.params.alpha))
        return np.maximum(samples, self.params.tau)
    
    def _enforce_tau_percentile(self, samples: np.ndarray, rng: Generator) -> np.ndarray:
        """Ensure exact percentile placement of tau for reproducibility."""
        n = len(samples)
        sorted_samples = np.sort(samples)
        
        # Calculate the position where tau should be
        position = self.params.tau_percentile * (n - 1)
        lower_idx = int(np.floor(position))
        upper_idx = int(np.ceil(position))
        
        # Place tau at the boundary
        sorted_samples[lower_idx] = self.params.tau
        if lower_idx != upper_idx:
            sorted_samples[upper_idx] = self.params.tau
        
        # Shuffle to remove ordering
        rng.shuffle(sorted_samples)
        return sorted_samples
    
    @classmethod
    def generate_batch(
        cls,
        params: DistributionParams,
        n_samples: int,
        batch_size: int,
        seed: int,
        n_jobs: int = 1
    ) -> list[np.ndarray]:
        """Generate multiple independent samples in parallel.
        
        Args:
            params: Distribution parameters.
            n_samples: Size of each sample.
            batch_size: Number of samples to generate.
            seed: Base random seed.
            n_jobs: Number of parallel jobs.
            
        Returns:
            List of sample arrays.
        """
        from joblib import Parallel, delayed
        
        dist = cls(params)
        
        def _generate_one(i: int) -> np.ndarray:
            return dist.generate(n_samples, seed=seed + i)
        
        results = Parallel(n_jobs=n_jobs)(
            delayed(_generate_one)(i) for i in range(batch_size)
        )
        # Filter out None results and cast to proper type
        return [r for r in results if r is not None]
