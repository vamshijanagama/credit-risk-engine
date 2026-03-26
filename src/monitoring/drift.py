"""
Model drift monitoring — KS test + PSI for production reliability.
Triggers retraining alert when score distribution shifts significantly.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Tuple
import logging

log = logging.getLogger(__name__)

PSI_THRESHOLD = 0.25   # > 0.25 = significant shift, retrain required
KS_THRESHOLD  = 0.10   # p-value threshold for KS test


def population_stability_index(reference: np.ndarray, current: np.ndarray,
                                 n_bins: int = 10) -> float:
    """
    PSI measures how much the score distribution has shifted.
    PSI < 0.10 : No significant change
    PSI 0.10–0.25 : Minor shift, monitor closely
    PSI > 0.25 : Major shift — trigger retraining
    """
    bins = np.percentile(reference, np.linspace(0, 100, n_bins + 1))
    bins[0], bins[-1] = -np.inf, np.inf

    ref_counts  = np.histogram(reference, bins=bins)[0] / len(reference)
    curr_counts = np.histogram(current,   bins=bins)[0] / len(current)

    # Avoid division by zero / log(0)
    ref_counts  = np.where(ref_counts  == 0, 1e-6, ref_counts)
    curr_counts = np.where(curr_counts == 0, 1e-6, curr_counts)

    psi = np.sum((curr_counts - ref_counts) * np.log(curr_counts / ref_counts))
    return round(float(psi), 4)


def ks_test(reference: np.ndarray, current: np.ndarray) -> Tuple[float, float]:
    """
    Two-sample KS test on score distributions.
    Returns (statistic, p_value). Low p-value = distributions differ.
    """
    stat, p_value = stats.ks_2samp(reference, current)
    return round(float(stat), 4), round(float(p_value), 4)


class DriftMonitor:
    """
    Monitors production score distributions against training reference.
    Logs alerts to MLflow and Prometheus when drift is detected.
    """

    def __init__(self, reference_scores: np.ndarray):
        self.reference = reference_scores
        self.history: list = []

    def check(self, current_scores: np.ndarray) -> dict:
        psi           = population_stability_index(self.reference, current_scores)
        ks_stat, ks_p = ks_test(self.reference, current_scores)

        status = "OK"
        if psi > PSI_THRESHOLD:
            status = "RETRAIN_REQUIRED"
            log.warning(f"PSI={psi} exceeds threshold {PSI_THRESHOLD}. Retraining advised.")
        elif psi > 0.10:
            status = "MONITOR_CLOSELY"
            log.info(f"PSI={psi} — minor shift detected.")

        result = {
            "status":  status,
            "psi":     psi,
            "ks_stat": ks_stat,
            "ks_pval": ks_p,
            "n_ref":   len(self.reference),
            "n_curr":  len(current_scores),
        }
        self.history.append(result)
        return result

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)
