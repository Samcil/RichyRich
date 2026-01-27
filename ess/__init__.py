"""
ESS - Empirical Size Simulation Package

A modular, high-performance library for empirical size analysis of statistical tests
using hybrid lognormal-Pareto distributions.

Example usage:
    >>> from ess import EmpiricalSizeAnalysis, AnalysisConfig
    >>> config = AnalysisConfig(orders=[4, 8], n_monte_carlo=100)
    >>> analysis = EmpiricalSizeAnalysis(data, config)
    >>> results = analysis.run()
    >>> print(results.summary())
"""

from .config import AnalysisConfig, DistributionParams
from .distribution import HybridDistribution
from .statistics import AuxiliaryStatistics
from .estimation import ParameterEstimator
from .weighting import OptimalWeighting
from .testing import HypothesisTester
from .analysis import EmpiricalSizeAnalysis
from .results import AnalysisResults, OrderResult

__all__ = [
    # Config
    "AnalysisConfig",
    "DistributionParams",
    # Core classes
    "HybridDistribution",
    "AuxiliaryStatistics", 
    "ParameterEstimator",
    "OptimalWeighting",
    "HypothesisTester",
    # Main API
    "EmpiricalSizeAnalysis",
    # Results
    "AnalysisResults",
    "OrderResult",
]

__version__ = "2.0.0"
