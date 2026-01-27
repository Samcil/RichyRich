"""
Hypothesis Testing Module.

This module implements the test statistics and p-value computation for
the indirect inference specification tests.

Follows Interface Segregation Principle - separate interfaces for 
different test variants.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, Tuple
import numpy as np

from .config import DistributionParams
from .distribution import HybridDistribution
from .statistics import AuxiliaryStatistics
from .estimation import ParameterEstimator

# Constant for random seed generation
_MAX_SEED = 10**9


class TestType(Enum):
    """Available test types."""
    UNWEIGHTED = auto()    # Test 1: Simple Euclidean distance
    OPTIMAL = auto()       # Test 1opt: Optimally weighted


@dataclass
class TestResult:
    """Result from a single hypothesis test.
    
    Attributes:
        test_statistic: The computed test statistic value.
        p_value: The p-value from bootstrap distribution.
        rejected: Whether the null hypothesis was rejected.
        test_type: The type of test performed.
    """
    test_statistic: float
    p_value: float
    rejected: bool
    test_type: TestType


@dataclass  
class BootstrapDistribution:
    """Bootstrap distribution of test statistics.
    
    Attributes:
        statistics: Array of bootstrap test statistics.
        observed: The observed test statistic.
    """
    statistics: np.ndarray
    observed: float
    
    def p_value(self, adjustment: float = 1.0) -> float:
        """Compute p-value with optional adjustment.
        
        Args:
            adjustment: Add to numerator and denominator for correction.
            
        Returns:
            p-value as proportion of bootstrap stats >= observed.
        """
        n_extreme = np.sum(self.statistics >= self.observed)
        return (n_extreme + adjustment) / (len(self.statistics) + adjustment)


class TestStatistic(ABC):
    """Abstract base class for test statistics."""
    
    @abstractmethod
    def compute(
        self, 
        observed_psi: np.ndarray, 
        expected_psi: np.ndarray,
        weight_matrix: Optional[np.ndarray] = None
    ) -> float:
        """Compute the test statistic.
        
        Args:
            observed_psi: Observed auxiliary statistics vector.
            expected_psi: Expected (mean simulated) auxiliary statistics.
            weight_matrix: Optional weighting matrix.
            
        Returns:
            Test statistic value.
        """
        ...


class UnweightedTestStatistic(TestStatistic):
    """Unweighted test statistic (Euclidean distance squared)."""
    
    def compute(
        self,
        observed_psi: np.ndarray,
        expected_psi: np.ndarray,
        weight_matrix: Optional[np.ndarray] = None
    ) -> float:
        """Compute ||psi_obs - psi_bar||^2."""
        diff = np.asarray(observed_psi) - np.asarray(expected_psi)
        return float(np.linalg.norm(diff) ** 2)


class OptimalTestStatistic(TestStatistic):
    """Optimally weighted test statistic."""
    
    def compute(
        self,
        observed_psi: np.ndarray,
        expected_psi: np.ndarray,
        weight_matrix: Optional[np.ndarray] = None
    ) -> float:
        """Compute ||W @ (psi_obs - psi_bar)||^2."""
        if weight_matrix is None:
            raise ValueError("weight_matrix required for optimal test")
        
        diff = np.asarray(observed_psi).flatten() - np.asarray(expected_psi).flatten()
        weighted_diff = weight_matrix @ diff
        return float(np.linalg.norm(weighted_diff) ** 2)


class HypothesisTester:
    """Performs hypothesis tests for distribution specification.
    
    This class provides a unified interface for performing both unweighted
    and optimally weighted specification tests using bootstrap for p-values.
    
    Example:
        >>> tester = HypothesisTester(moment_order=4)
        >>> result_unweighted = tester.test(
        ...     data, params, test_type=TestType.UNWEIGHTED
        ... )
        >>> result_optimal = tester.test(
        ...     data, params, test_type=TestType.OPTIMAL,
        ...     weight_matrix=W
        ... )
    """
    
    def __init__(
        self,
        moment_order: int,
        n_simulations: int = 200,
        n_bootstrap: int = 299,
        significance_level: float = 0.05
    ):
        """Initialize tester.
        
        Args:
            moment_order: Order of auxiliary statistics to use.
            n_simulations: Number of simulations S for expected psi.
            n_bootstrap: Number of bootstrap replications B.
            significance_level: Alpha level for rejection.
        """
        self.moment_order = moment_order
        self.n_simulations = n_simulations
        self.n_bootstrap = n_bootstrap
        self.significance_level = significance_level
        
        # Test statistic computers
        self._test_stats = {
            TestType.UNWEIGHTED: UnweightedTestStatistic(),
            TestType.OPTIMAL: OptimalTestStatistic(),
        }
    
    def test(
        self,
        data: np.ndarray,
        params: DistributionParams,
        test_type: TestType = TestType.UNWEIGHTED,
        weight_matrix: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ) -> TestResult:
        """Perform hypothesis test.
        
        Args:
            data: Observed data array.
            params: Distribution parameters under H0.
            test_type: Type of test to perform.
            weight_matrix: Required for OPTIMAL test.
            seed: Random seed for reproducibility.
            
        Returns:
            TestResult with statistic, p-value, and rejection decision.
        """
        n = len(data)
        test_stat = self._test_stats[test_type]
        dist = HybridDistribution(params)
        
        # Set up RNG
        rng = np.random.default_rng(seed)
        
        # Compute observed auxiliary statistics
        observed_psi = AuxiliaryStatistics(data).get_vector(self.moment_order)
        
        # Compute expected psi from S simulations
        simulated_psi = np.array([
            AuxiliaryStatistics(
                dist.generate(n, rng=np.random.default_rng(rng.integers(_MAX_SEED)))
            ).get_vector(self.moment_order)
            for _ in range(self.n_simulations)
        ])
        expected_psi = np.mean(simulated_psi, axis=0)
        
        # Compute observed test statistic
        W_observed = test_stat.compute(observed_psi, expected_psi, weight_matrix)
        
        # Bootstrap distribution
        bootstrap_stats = []
        for _ in range(self.n_bootstrap):
            boot_data = dist.generate(n, rng=np.random.default_rng(rng.integers(_MAX_SEED)))
            boot_psi = AuxiliaryStatistics(boot_data).get_vector(self.moment_order)
            boot_stat = test_stat.compute(expected_psi, boot_psi, weight_matrix)
            bootstrap_stats.append(boot_stat)
        
        bootstrap_stats = np.array(bootstrap_stats)
        
        # Compute p-value
        bootstrap_dist = BootstrapDistribution(bootstrap_stats, W_observed)
        p_value = bootstrap_dist.p_value(adjustment=1.0)
        
        return TestResult(
            test_statistic=W_observed,
            p_value=p_value,
            rejected=p_value < self.significance_level,
            test_type=test_type,
        )
    
    def test_both(
        self,
        data: np.ndarray,
        params: DistributionParams,
        weight_matrix: np.ndarray,
        seed: Optional[int] = None
    ) -> Tuple[TestResult, TestResult]:
        """Perform both unweighted and optimal tests efficiently.
        
        This method shares simulated data between tests for efficiency.
        
        Args:
            data: Observed data array.
            params: Distribution parameters under H0.
            weight_matrix: Weighting matrix for optimal test.
            seed: Random seed.
            
        Returns:
            Tuple of (unweighted_result, optimal_result).
        """
        n = len(data)
        dist = HybridDistribution(params)
        rng = np.random.default_rng(seed)
        
        unweighted_stat = self._test_stats[TestType.UNWEIGHTED]
        optimal_stat = self._test_stats[TestType.OPTIMAL]
        
        # Compute observed psi
        observed_psi = AuxiliaryStatistics(data).get_vector(self.moment_order)
        
        # Simulate for expected psi
        simulated_psi = np.array([
            AuxiliaryStatistics(
                dist.generate(n, rng=np.random.default_rng(rng.integers(_MAX_SEED)))
            ).get_vector(self.moment_order)
            for _ in range(self.n_simulations)
        ])
        expected_psi = np.mean(simulated_psi, axis=0)
        
        # Observed test statistics
        W_unweighted = unweighted_stat.compute(observed_psi, expected_psi)
        W_optimal = optimal_stat.compute(observed_psi, expected_psi, weight_matrix)
        
        # Bootstrap for both tests simultaneously
        boot_unweighted = []
        boot_optimal = []
        
        for _ in range(self.n_bootstrap):
            boot_data = dist.generate(n, rng=np.random.default_rng(rng.integers(_MAX_SEED)))
            boot_psi = AuxiliaryStatistics(boot_data).get_vector(self.moment_order)
            
            boot_unweighted.append(
                unweighted_stat.compute(expected_psi, boot_psi)
            )
            boot_optimal.append(
                optimal_stat.compute(expected_psi, boot_psi, weight_matrix)
            )
        
        # P-values
        p_unweighted = BootstrapDistribution(
            np.array(boot_unweighted), W_unweighted
        ).p_value(adjustment=1.0)
        
        p_optimal = BootstrapDistribution(
            np.array(boot_optimal), W_optimal
        ).p_value(adjustment=1.0)
        
        return (
            TestResult(
                W_unweighted, p_unweighted,
                p_unweighted < self.significance_level,
                TestType.UNWEIGHTED
            ),
            TestResult(
                W_optimal, p_optimal,
                p_optimal < self.significance_level,
                TestType.OPTIMAL
            ),
        )


class TauSelector:
    """Selects optimal tau threshold via specification testing."""
    
    def __init__(
        self,
        moment_order: int,
        n_simulations: int = 1000,
        n_bootstrap: int = 1000,
        significance_level: float = 0.05
    ):
        """Initialize selector.
        
        Args:
            moment_order: Order for auxiliary statistics.
            n_simulations: S for tau evaluation.
            n_bootstrap: R for p-value computation.
            significance_level: Alpha for rejection.
        """
        self.moment_order = moment_order
        self.n_simulations = n_simulations
        self.n_bootstrap = n_bootstrap
        self.significance_level = significance_level
    
    def select(
        self,
        data: np.ndarray,
        tau_candidates: np.ndarray,
        seed: Optional[int] = None
    ) -> Tuple[Optional[float], Optional[int]]:
        """Select optimal tau from candidates.
        
        The method selects the first tau that is not rejected by the
        specification test, with minimum discrepancy.
        
        Args:
            data: Observed data array.
            tau_candidates: Array of candidate tau values.
            seed: Random seed.
            
        Returns:
            Tuple of (best_tau, corresponding_percentile_index) or (None, None).
        """
        best_tau = None
        best_idx = None
        min_q = float('inf')
        
        estimator = ParameterEstimator()
        n = len(data)
        
        rng = np.random.default_rng(seed)
        
        for idx, tau in enumerate(tau_candidates):
            try:
                params = estimator.estimate(data, tau)
                dist = HybridDistribution(params)
                
                # Generate synthetic data at this tau
                synthetic = dist.generate(n, rng=np.random.default_rng(rng.integers(_MAX_SEED)))
                
                # Compute observed statistic on synthetic
                psi_obs = AuxiliaryStatistics(synthetic).get(self.moment_order)
                
                # Simulate for expected
                psi_sims = np.array([
                    AuxiliaryStatistics(
                        dist.generate(n, rng=np.random.default_rng(rng.integers(_MAX_SEED)))
                    ).get(self.moment_order)
                    for _ in range(self.n_simulations)
                ])
                psi_mean = np.mean(psi_sims)
                
                q = (psi_obs - psi_mean) ** 2
                
                # Simulate for bootstrap p-value
                q_bootstrap = np.array([
                    (AuxiliaryStatistics(
                        dist.generate(n, rng=np.random.default_rng(rng.integers(_MAX_SEED)))
                    ).get(self.moment_order) - psi_mean) ** 2
                    for _ in range(self.n_bootstrap)
                ])
                
                p_value = np.mean(q_bootstrap >= q)
                
                # Select if not rejected and has smaller Q
                if p_value >= self.significance_level and q < min_q:
                    min_q = q
                    best_tau = tau
                    best_idx = idx
                    
            except Exception:
                continue
        
        return best_tau, best_idx
