"""
Main Analysis Module - The Public API.

This module provides the high-level API for running empirical size analysis.
It orchestrates all the other modules while providing a clean, simple interface.

This is the main entry point for users of the library.
"""

from __future__ import annotations

from typing import Optional, List, Tuple, Callable
import numpy as np
from joblib import Parallel, delayed

from .config import AnalysisConfig, DistributionParams
from .distribution import HybridDistribution
from .statistics import AuxiliaryStatistics
from .estimation import ParameterEstimator
from .weighting import OptimalWeighting
from .testing import TauSelector
from .results import AnalysisResults, OrderResult


class EmpiricalSizeAnalysis:
    """Main class for running empirical size analysis.
    
    This class provides a high-level, easy-to-use API for performing
    empirical size analysis of specification tests on income/wealth
    distribution data.
    
    The analysis follows these steps for each moment order:
    1. Select optimal tau threshold via specification testing
    2. Estimate distribution parameters (mu, sigma, alpha)
    3. Select optimal regularization parameter (beta)
    4. Run Monte Carlo simulations to compute empirical sizes
    
    Example:
        >>> from ess import EmpiricalSizeAnalysis, AnalysisConfig
        >>> 
        >>> # Load your data
        >>> data = np.array([...])
        >>> 
        >>> # Configure analysis
        >>> config = AnalysisConfig(
        ...     orders=[4, 8, 16],
        ...     n_monte_carlo=100,
        ...     seed=42
        ... )
        >>> 
        >>> # Run analysis
        >>> analysis = EmpiricalSizeAnalysis(data, config)
        >>> results = analysis.run()
        >>> 
        >>> # View results
        >>> print(results.summary())
        >>> df = results.to_dataframe()
    """
    
    def __init__(self, data: np.ndarray, config: Optional[AnalysisConfig] = None):
        """Initialize analysis with data and configuration.
        
        Args:
            data: Input data array (income/wealth observations).
            config: Analysis configuration (uses defaults if not provided).
        """
        self.data = np.asarray(data, dtype=np.float64)
        self.config = config or AnalysisConfig()
        
        # Validate data
        if len(self.data) == 0:
            raise ValueError("Data array cannot be empty")
        if np.any(self.data <= 0):
            raise ValueError("All data values must be positive")
        
        # Precompute tau candidates
        self._tau_grid = self.config.tau_grid
        self._tau_values = np.percentile(self.data, self._tau_grid)
        
        # Initialize components
        self._estimator = ParameterEstimator()
        self._tau_selector = TauSelector(
            moment_order=1,  # Will be updated per order
            n_simulations=1000,
            n_bootstrap=1000,
            significance_level=self.config.significance_level
        )
    
    def run(self, progress_callback: Optional[Callable[[str], None]] = None) -> AnalysisResults:
        """Run the complete empirical size analysis.
        
        Args:
            progress_callback: Optional callback for progress updates.
            
        Returns:
            AnalysisResults containing all computed results.
        """
        results = AnalysisResults(
            data_summary={
                'n': len(self.data),
                'min': float(self.data.min()),
                'max': float(self.data.max()),
                'mean': float(self.data.mean()),
                'median': float(np.median(self.data)),
            },
            config_summary={
                'orders': self.config.orders,
                'M': self.config.n_monte_carlo,
                'S': self.config.n_simulations,
                'R': self.config.n_bootstrap,
                'alpha': self.config.significance_level,
                'seed': self.config.seed,
            }
        )
        
        if self.config.verbose:
            self._log("Starting empirical size analysis")
            self._log(f"Data: {len(self.data)} observations, range [{self.data.min():.2f}, {self.data.max():.2f}]")
            self._log(f"Orders to analyze: {self.config.orders}")
        
        for order in self.config.orders:
            if self.config.verbose:
                self._log(f"\n{'='*60}")
                self._log(f"Processing Order {order}")
                self._log('='*60)
            
            if progress_callback:
                progress_callback(f"Processing order {order}")
            
            order_result = self._analyze_order(order)
            
            if order_result is not None:
                results.add_result(order_result)
                
                if self.config.verbose:
                    self._log(f"Order {order} complete:")
                    self._log(f"  Empirical size (unweighted): {order_result.empirical_size_unweighted:.4f}")
                    self._log(f"  Empirical size (optimal): {order_result.empirical_size_optimal:.4f}")
        
        if self.config.verbose:
            self._log(f"\n{'='*60}")
            self._log("Analysis complete!")
            self._log('='*60)
        
        return results
    
    def _analyze_order(self, order: int) -> Optional[OrderResult]:
        """Analyze a single moment order.
        
        Args:
            order: The moment order to analyze.
            
        Returns:
            OrderResult or None if analysis failed.
        """
        # Step 1: Select optimal tau
        if self.config.verbose:
            self._log("Step 1: Selecting optimal tau...")
        
        tau_selector = TauSelector(
            moment_order=order,
            n_simulations=1000,
            n_bootstrap=1000,
            significance_level=self.config.significance_level
        )
        
        best_tau, tau_idx = tau_selector.select(
            self.data, 
            self._tau_values,
            seed=self.config.seed
        )
        
        if best_tau is None:
            if self.config.verbose:
                self._log(f"Warning: Could not find optimal tau for order {order}")
            return None
        
        tau_percentile = int(self._tau_grid[tau_idx]) if tau_idx is not None else None
        
        if self.config.verbose:
            self._log(f"  Selected tau: {best_tau:.2f} ({tau_percentile}th percentile)")
        
        # Step 2: Estimate parameters
        if self.config.verbose:
            self._log("Step 2: Estimating parameters...")
        
        params = self._estimator.estimate(self.data, best_tau)
        
        if self.config.verbose:
            self._log(f"  mu={params.mu:.4f}, sigma={params.sigma:.4f}, alpha={params.alpha:.4f}")
        
        # Step 3: Select optimal beta
        if self.config.verbose:
            self._log("Step 3: Selecting optimal beta...")
        
        weighting = OptimalWeighting(
            moment_order=order,
            n_simulations=self.config.n_simulations,
            n_bootstrap=self.config.n_bootstrap
        )
        
        # Get regularization candidates (guaranteed non-None after __post_init__)
        c_values = self.config.regularization_candidates
        assert c_values is not None, "regularization_candidates should be set in __post_init__"
        
        best_beta, _ = weighting.select_beta(
            self.data,
            best_tau,
            c_values,
            self._tau_grid,
            seed=self.config.seed
        )
        
        if self.config.verbose:
            self._log(f"  Selected beta: {best_beta:.6f}")
        
        # Step 4: Run Monte Carlo repetitions
        if self.config.verbose:
            self._log(f"Step 4: Running {self.config.n_monte_carlo} Monte Carlo repetitions...")
        
        mc_results = self._run_monte_carlo(order, params, best_beta)
        
        # Aggregate results
        rejected_unweighted = sum(1 for r in mc_results if r[0])
        rejected_optimal = sum(1 for r in mc_results if r[1])
        
        # Use last p-values for reporting (could also average)
        last_p_unweighted = mc_results[-1][2] if mc_results else 0.0
        last_p_optimal = mc_results[-1][3] if mc_results else 0.0
        
        return OrderResult(
            order=order,
            best_tau=best_tau,
            tau_percentile=tau_percentile,
            mu_estimated=params.mu,
            sigma_estimated=params.sigma,
            alpha_estimated=params.alpha,
            beta_selected=best_beta,
            p_value_unweighted=last_p_unweighted,
            p_value_optimal=last_p_optimal,
            rejected_unweighted=rejected_unweighted,
            rejected_optimal=rejected_optimal,
            n_monte_carlo=self.config.n_monte_carlo,
            significance_level=self.config.significance_level,
        )
    
    def _run_monte_carlo(
        self, 
        order: int, 
        params: DistributionParams,
        beta: float
    ) -> List[Tuple[bool, bool, float, float]]:
        """Run Monte Carlo repetitions for a given order.
        
        Args:
            order: Moment order.
            params: Distribution parameters.
            beta: Regularization parameter.
            
        Returns:
            List of (rejected_unweighted, rejected_optimal, p_unweighted, p_optimal).
        """
        n_jobs = self.config.get_effective_n_jobs()
        
        def _single_iteration(iteration: int) -> Tuple[bool, bool, float, float]:
            """Single Monte Carlo iteration."""
            iter_seed = self.config.seed + iteration * 1000
            
            dist = HybridDistribution(params)
            n = len(self.data)
            
            # Generate observed data
            observed_data = dist.generate(n, seed=iter_seed)
            observed_psi = AuxiliaryStatistics(observed_data).get_vector(order)
            
            # Generate S simulated datasets for expected psi
            simulated_psi = np.array([
                AuxiliaryStatistics(
                    dist.generate(n, seed=iter_seed + 1 + s)
                ).get_vector(order)
                for s in range(self.config.n_simulations)
            ])
            expected_psi = np.mean(simulated_psi, axis=0)
            
            # Compute kernel and optimal weights
            weighting = OptimalWeighting(
                order, self.config.n_simulations, self.config.n_bootstrap
            )
            kernel = weighting.compute_kernel(simulated_psi)
            weight_matrix = weighting.compute_optimal_weights(kernel, beta)
            
            # Compute test statistics
            diff = observed_psi - expected_psi
            W_unweighted = float(np.linalg.norm(diff) ** 2)
            W_optimal = float(np.linalg.norm(weight_matrix @ diff) ** 2)
            
            # Bootstrap distribution
            boot_unweighted = []
            boot_optimal = []
            
            for b in range(self.config.n_bootstrap):
                boot_data = dist.generate(n, seed=iter_seed + self.config.n_simulations + b)
                boot_psi = AuxiliaryStatistics(boot_data).get_vector(order)
                boot_diff = expected_psi - boot_psi
                
                boot_unweighted.append(float(np.linalg.norm(boot_diff) ** 2))
                boot_optimal.append(float(np.linalg.norm(weight_matrix @ boot_diff) ** 2))
            
            # P-values with correction
            p_unweighted = (np.sum(np.array(boot_unweighted) >= W_unweighted) + 1) / (self.config.n_bootstrap + 1)
            p_optimal = (np.sum(np.array(boot_optimal) >= W_optimal) + 1) / (self.config.n_bootstrap + 1)
            
            rejected_unweighted = bool(p_unweighted < self.config.significance_level)
            rejected_optimal = bool(p_optimal < self.config.significance_level)
            
            return rejected_unweighted, rejected_optimal, float(p_unweighted), float(p_optimal)
        
        # Run in parallel
        if self.config.use_progress_bar and self.config.verbose:
            try:
                from rich.progress import Progress, BarColumn, TimeElapsedColumn, TimeRemainingColumn
                
                with Progress(
                    "[progress.description]{task.description}",
                    BarColumn(),
                    "[progress.percentage]{task.percentage:>3.0f}%",
                    TimeElapsedColumn(),
                    TimeRemainingColumn(),
                ) as progress:
                    task = progress.add_task(f"Order {order}", total=self.config.n_monte_carlo)
                    
                    results: list[Tuple[bool, bool, float, float]] = []
                    parallel = Parallel(n_jobs=n_jobs, return_as='generator')
                    
                    for result in parallel(delayed(_single_iteration)(i) for i in range(self.config.n_monte_carlo)):
                        if result is not None:
                            results.append(result)
                        progress.update(task, advance=1)
                    
                    return results
                    
            except ImportError:
                pass  # Fall back to regular parallel
        
        # Regular parallel execution
        parallel_results = Parallel(n_jobs=n_jobs)(
            delayed(_single_iteration)(i) for i in range(self.config.n_monte_carlo)
        )
        return [r for r in parallel_results if r is not None]
    
    def _log(self, message: str) -> None:
        """Print log message if verbose mode is enabled."""
        if self.config.verbose:
            print(message)


def run_analysis(
    data: np.ndarray,
    orders: Optional[List[int]] = None,
    n_monte_carlo: int = 1,
    seed: int = 1234,
    verbose: bool = True,
    **kwargs
) -> AnalysisResults:
    """Convenience function for running empirical size analysis.
    
    This is the simplest way to run an analysis with sensible defaults.
    
    Args:
        data: Input data array.
        orders: List of moment orders (default: [4]).
        n_monte_carlo: Number of Monte Carlo repetitions.
        seed: Random seed.
        verbose: Whether to print progress.
        **kwargs: Additional arguments passed to AnalysisConfig.
        
    Returns:
        AnalysisResults object.
        
    Example:
        >>> results = run_analysis(data, orders=[4, 8], n_monte_carlo=100)
        >>> print(results.summary())
    """
    config = AnalysisConfig(
        orders=orders or [4],
        n_monte_carlo=n_monte_carlo,
        seed=seed,
        verbose=verbose,
        **kwargs
    )
    
    analysis = EmpiricalSizeAnalysis(data, config)
    return analysis.run()
