"""
Auxiliary Statistics Computation.

This module computes comprehensive auxiliary statistics used for the indirect
inference testing procedure. The statistics include percentiles, quantile ratios,
inequality measures, and fine-grained distributional features.

Follows DRY principle - all percentile computations are centralized here.
"""

from __future__ import annotations

import numpy as np


class AuxiliaryStatistics:
    """Computes auxiliary statistics for indirect inference.
    
    This class provides efficient computation of a rich set of summary statistics
    that capture the shape of income/wealth distributions. Statistics are computed
    once and cached for efficiency.
    
    The statistic vector includes:
    - Standard percentiles (25th, 50th, 75th, 90th, 95th)
    - Multiple sets of fine-grained percentiles  
    - Quantile ratios capturing inequality
    - Gini coefficient and Theil index
    - Fine-grained percentile ratios
    
    Example:
        >>> stats = AuxiliaryStatistics(data)
        >>> value = stats.get(order=4)  # Get 4th auxiliary statistic
        >>> vector = stats.get_vector(max_order=10)  # Get first 10 statistics
    """
    
    # Percentile definitions (class-level constants to avoid recomputation)
    PERCENTILES_BASE = np.array([25, 50, 75, 90, 95])
    PERCENTILES_SET2 = np.array([5, 10, 15, 20, 30, 35, 40, 45, 55, 60, 65, 70, 80, 85])
    PERCENTILES_SET3 = np.array([4, 8, 12, 16, 24, 28, 32, 36, 44, 48, 52, 56, 64, 68, 72])
    PERCENTILES_SET4 = np.array([7, 14, 21, 42, 49, 63, 77, 84, 91, 98])
    PERCENTILES_SET5 = np.array([9, 19, 29, 39, 49, 59, 69, 79, 89, 99])
    PERCENTILES_FINE = np.arange(1, 100)
    
    def __init__(self, data: np.ndarray):
        """Initialize with data array.
        
        Args:
            data: 1D array of observations.
        """
        self._data = np.asarray(data, dtype=np.float64)
        self._stats: np.ndarray | None = None
    
    @property
    def data(self) -> np.ndarray:
        """The underlying data array."""
        return self._data
    
    @property
    def stats_vector(self) -> np.ndarray:
        """Full vector of all auxiliary statistics (computed lazily)."""
        if self._stats is None:
            self._stats = self._compute_all_statistics()
        return self._stats
    
    @property
    def n_statistics(self) -> int:
        """Total number of available statistics."""
        return len(self.stats_vector)
    
    def get(self, order: int) -> float:
        """Get a single auxiliary statistic by order (1-indexed).
        
        Args:
            order: The statistic index (1-based).
            
        Returns:
            The statistic value.
            
        Raises:
            ValueError: If order is out of range.
        """
        if order < 1 or order > self.n_statistics:
            raise ValueError(
                f"Order must be between 1 and {self.n_statistics}, got {order}"
            )
        return self.stats_vector[order - 1]
    
    def get_vector(self, max_order: int) -> np.ndarray:
        """Get statistics vector up to max_order.
        
        Args:
            max_order: Maximum order to include.
            
        Returns:
            Array of statistics from order 1 to max_order.
        """
        if max_order > self.n_statistics:
            raise ValueError(
                f"max_order {max_order} exceeds available statistics {self.n_statistics}"
            )
        return self.stats_vector[:max_order].copy()
    
    def _compute_all_statistics(self) -> np.ndarray:
        """Compute all auxiliary statistics efficiently."""
        data = self._data
        
        # Compute all percentile sets at once for efficiency
        p_base = np.percentile(data, self.PERCENTILES_BASE)
        p_set2 = np.percentile(data, self.PERCENTILES_SET2)
        p_set3 = np.percentile(data, self.PERCENTILES_SET3)
        p_set4 = np.percentile(data, self.PERCENTILES_SET4)
        p_set5 = np.percentile(data, self.PERCENTILES_SET5)
        p_fine = np.percentile(data, self.PERCENTILES_FINE)
        
        # Compute quantile ratios
        q_ratios_base = self._compute_base_ratios(p_base)
        q_ratios_2 = self._compute_set2_ratios(p_set2)
        q_ratios_3 = self._compute_set3_ratios(p_set3)
        q_ratios_4 = self._compute_set4_ratios(p_set4)
        q_ratios_5 = self._compute_set5_ratios(p_set5)
        q_ratios_mixed = self._compute_mixed_ratios(p_set4, p_set5)
        q_ratios_combined = self._compute_combined_ratios(p_set2, p_set3)
        
        # Inequality measures
        gini = self._compute_gini(data)
        theil = self._compute_theil(data)
        
        # Fine-grained percentile ratios
        fine_ratios = p_fine[1:] / p_fine[:-1]
        
        # Assemble full statistics vector
        return np.hstack([
            p_base, q_ratios_base, gini, theil,
            p_set2, q_ratios_2,
            p_set3, q_ratios_3, q_ratios_combined,
            p_set4, q_ratios_4,
            p_set5, q_ratios_5,
            q_ratios_mixed,
            p_fine, fine_ratios
        ])
    
    @staticmethod
    def _compute_base_ratios(p: np.ndarray) -> np.ndarray:
        """Compute ratios from base percentiles."""
        return np.array([
            p[2] / p[0],  # 75/25
            p[3] / p[1],  # 90/50
            p[3] / p[0],  # 90/25
            p[4] / p[2],  # 95/75
        ])
    
    @staticmethod
    def _compute_set2_ratios(p: np.ndarray) -> np.ndarray:
        """Compute ratios from percentile set 2."""
        return np.array([
            p[5] / p[1], p[9] / p[3], p[9] / p[1], p[11] / p[9],
            p[11] / p[3], p[11] / p[1], p[13] / p[11], p[13] / p[9],
            p[13] / p[3], p[13] / p[1], p[13] / p[5], p[13] / p[7],
            p[13] / p[4], p[13] / p[0], p[13] / p[2]
        ])
    
    @staticmethod
    def _compute_set3_ratios(p: np.ndarray) -> np.ndarray:
        """Compute ratios from percentile set 3."""
        return np.array([
            p[4] / p[0], p[6] / p[2], p[8] / p[4], p[10] / p[6],
            p[12] / p[8], p[14] / p[10], p[14] / p[0], p[13] / p[1],
            p[11] / p[3], p[7] / p[5]
        ])
    
    @staticmethod
    def _compute_set4_ratios(p: np.ndarray) -> np.ndarray:
        """Compute ratios from percentile set 4."""
        return np.array([
            p[3] / p[0], p[4] / p[1], p[5] / p[2], p[6] / p[3],
            p[7] / p[4], p[8] / p[5], p[9] / p[6], p[9] / p[0],
            p[8] / p[2], p[7] / p[1]
        ])
    
    @staticmethod
    def _compute_set5_ratios(p: np.ndarray) -> np.ndarray:
        """Compute ratios from percentile set 5."""
        return np.array([
            p[2] / p[0], p[3] / p[1], p[4] / p[2], p[5] / p[3],
            p[5] / p[0], p[4] / p[1], p[3] / p[0]
        ])
    
    @staticmethod
    def _compute_mixed_ratios(p4: np.ndarray, p5: np.ndarray) -> np.ndarray:
        """Compute mixed ratios between percentile sets 4 and 5."""
        return np.array([
            p5[9] / p4[0], p5[8] / p4[1], p4[9] / p5[0], p4[8] / p5[1],
            p5[5] / p4[5], p4[4] / p5[4], p5[2] / p4[2], p4[3] / p5[3],
            p5[6] / p4[6], p4[7] / p5[7]
        ])
    
    @staticmethod
    def _compute_combined_ratios(p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
        """Compute combined ratios between percentile sets 2 and 3."""
        return np.array([
            p3[14] / p2[0], p2[13] / p3[0], p2[12] / p3[1], p3[13] / p2[2],
            p3[12] / p2[3], p2[11] / p3[3], p3[11] / p2[4], p2[9] / p3[6],
            p3[8] / p2[7], p3[4] / p2[5]
        ])
    
    @staticmethod
    def _compute_gini(data: np.ndarray) -> float:
        """Compute Gini coefficient."""
        n = len(data)
        if n == 0:
            return 0.0
        # Mean absolute difference / (2 * mean)
        mad = np.abs(np.subtract.outer(data, data)).mean()
        return mad / (2 * np.mean(data))
    
    @staticmethod
    def _compute_theil(data: np.ndarray) -> float:
        """Compute Theil index."""
        mean_val = np.mean(data)
        if mean_val <= 0:
            return 0.0
        ratios = data / mean_val
        # Avoid log(0) by filtering
        valid = ratios > 0
        return float(np.mean(ratios[valid] * np.log(ratios[valid])))


def compute_statistics(data: np.ndarray, order: int) -> float:
    """Convenience function to compute a single statistic.
    
    Args:
        data: Input data array.
        order: Statistic order (1-indexed).
        
    Returns:
        The computed statistic value.
    """
    return float(AuxiliaryStatistics(data).get(order))


def compute_statistics_vector(data: np.ndarray, max_order: int) -> np.ndarray:
    """Convenience function to compute statistics vector.
    
    Args:
        data: Input data array.
        max_order: Maximum order to include.
        
    Returns:
        Array of statistics.
    """
    return AuxiliaryStatistics(data).get_vector(max_order)
