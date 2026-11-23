import numpy as np
import pandas as pd

from scripts.analyze_ig_audit_h4 import correlation_change


def test_identical_paired_mass_has_zero_bootstrap_correlation_change():
    rng = np.random.default_rng(12)
    frame = pd.DataFrame(
        rng.normal(size=(30, 4)), columns=["hypothesis_mass", "delta_prem", "n_p", "n_h"]
    )
    frame["label"] = np.arange(30) % 3
    for partial in [False, True]:
        result = correlation_change(frame, frame.copy(), partial)
        assert result["estimate"] == 0
        assert result["lower"] == result["upper"] == 0
        assert result["valid_resamples"] == 1000
