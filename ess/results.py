"""
Results containers for analysis outputs.

This module defines immutable dataclasses for storing and presenting
analysis results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import pandas as pd


@dataclass(frozen=True)
class OrderResult:
    """Results for a single moment order.
    
    Attributes:
        order: The moment order analyzed.
        best_tau: Selected optimal tau threshold.
        tau_percentile: Percentile corresponding to best_tau.
        mu_estimated: Estimated mu parameter.
        sigma_estimated: Estimated sigma parameter.
        alpha_estimated: Estimated alpha parameter.
        beta_selected: Selected regularization parameter.
        p_value_unweighted: P-value for unweighted test.
        p_value_optimal: P-value for optimally weighted test.
        rejected_unweighted: Rejection count for unweighted test.
        rejected_optimal: Rejection count for optimal test.
        n_monte_carlo: Number of Monte Carlo repetitions.
        significance_level: Alpha level used for testing.
    """
    order: int
    best_tau: float
    tau_percentile: Optional[int]
    mu_estimated: float
    sigma_estimated: float
    alpha_estimated: float
    beta_selected: float
    p_value_unweighted: float
    p_value_optimal: float
    rejected_unweighted: int
    rejected_optimal: int
    n_monte_carlo: int
    significance_level: float
    
    @property
    def empirical_size_unweighted(self) -> float:
        """Empirical size (rejection rate) for unweighted test."""
        return self.rejected_unweighted / self.n_monte_carlo
    
    @property
    def empirical_size_optimal(self) -> float:
        """Empirical size (rejection rate) for optimal test."""
        return self.rejected_optimal / self.n_monte_carlo
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'Order': self.order,
            'Best_Tau': self.best_tau,
            'Percentile': self.tau_percentile,
            'mu': self.mu_estimated,
            'sigma': self.sigma_estimated,
            'alpha': self.alpha_estimated,
            'beta': self.beta_selected,
            'P_value_Test1': self.p_value_unweighted,
            'P_value_Test1opt': self.p_value_optimal,
            'Empirical_Size_Test1': self.empirical_size_unweighted,
            'Empirical_Size_Test1opt': self.empirical_size_optimal,
            'Rejections_Test1': self.rejected_unweighted,
            'Rejections_Test1opt': self.rejected_optimal,
            'M': self.n_monte_carlo,
            'Nominal_Size': self.significance_level,
        }


@dataclass
class AnalysisResults:
    """Complete results from empirical size analysis.
    
    This class aggregates results across all moment orders and provides
    convenient methods for export and visualization.
    
    Example:
        >>> results = analysis.run()
        >>> df = results.to_dataframe()
        >>> print(results.summary())
    """
    order_results: List[OrderResult] = field(default_factory=list)
    data_summary: Optional[Dict[str, float]] = None
    config_summary: Optional[Dict[str, Any]] = None
    
    def __len__(self) -> int:
        return len(self.order_results)
    
    def __getitem__(self, order: int) -> Optional[OrderResult]:
        """Get result for a specific order."""
        for result in self.order_results:
            if result.order == order:
                return result
        return None
    
    def add_result(self, result: OrderResult) -> None:
        """Add an order result."""
        self.order_results.append(result)
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to pandas DataFrame.
        
        Returns:
            DataFrame with one row per order.
        """
        if not self.order_results:
            return pd.DataFrame()
        
        rows = [r.to_dict() for r in self.order_results]
        return pd.DataFrame(rows)
    
    def to_csv(self, path: str) -> None:
        """Export results to CSV file.
        
        Args:
            path: Output file path.
        """
        self.to_dataframe().to_csv(path, index=False)
    
    def summary(self) -> str:
        """Generate text summary of results.
        
        Returns:
            Formatted string summary.
        """
        lines = []
        lines.append("=" * 80)
        lines.append("EMPIRICAL SIZE ANALYSIS RESULTS")
        lines.append("=" * 80)
        
        if self.data_summary:
            lines.append(f"\nData: {self.data_summary.get('n', 'N/A')} observations")
            lines.append(f"Range: {self.data_summary.get('min', 0):.2f} to {self.data_summary.get('max', 0):.2f}")
        
        if self.config_summary:
            lines.append("\nConfiguration:")
            lines.append(f"  Monte Carlo repetitions (M): {self.config_summary.get('M', 'N/A')}")
            lines.append(f"  Simulations (S): {self.config_summary.get('S', 'N/A')}")
            lines.append(f"  Bootstrap (R): {self.config_summary.get('R', 'N/A')}")
            lines.append(f"  Significance level: {self.config_summary.get('alpha', 'N/A')}")
        
        lines.append("\n" + "-" * 80)
        lines.append("RESULTS BY ORDER")
        lines.append("-" * 80)
        
        for result in self.order_results:
            lines.append(f"\nOrder {result.order}:")
            lines.append(f"  Best tau: {result.best_tau:.2f} ({result.tau_percentile}th percentile)")
            lines.append(f"  Estimated params: mu={result.mu_estimated:.4f}, "
                        f"sigma={result.sigma_estimated:.4f}, alpha={result.alpha_estimated:.4f}")
            lines.append(f"  Beta selected: {result.beta_selected:.6f}")
            lines.append("  Test 1 (unweighted):")
            lines.append(f"    P-value: {result.p_value_unweighted:.4f}")
            lines.append(f"    Empirical size: {result.empirical_size_unweighted:.4f}")
            lines.append("  Test 1opt (optimal):")
            lines.append(f"    P-value: {result.p_value_optimal:.4f}")
            lines.append(f"    Empirical size: {result.empirical_size_optimal:.4f}")
        
        lines.append("\n" + "=" * 80)
        
        # Summary table
        df = self.to_dataframe()
        if not df.empty:
            lines.append("\nSUMMARY TABLE")
            lines.append("-" * 80)
            summary_cols = ['Order', 'Best_Tau', 'Percentile', 
                          'Empirical_Size_Test1', 'Empirical_Size_Test1opt']
            with pd.option_context('display.max_columns', None, 'display.width', 120):
                lines.append(df[summary_cols].to_string(index=False, float_format='%.4f'))
        
        lines.append("=" * 80)
        
        return "\n".join(lines)
    
    def __repr__(self) -> str:
        return f"AnalysisResults(n_orders={len(self)}, orders={[r.order for r in self.order_results]})"
