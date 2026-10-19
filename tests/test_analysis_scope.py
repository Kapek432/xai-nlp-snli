import pandas as pd

from baselines.tfidf_lr import TfidfLogRegBaseline
from common.tasks import get_dataset
from scripts.analyze_baseline_features import _analyze_model


def test_generic_polish_pair_analysis_includes_both_segments():
    frame = pd.DataFrame(
        {
            "premise": ["pies biega", "kot śpi", "ptak lata"] * 2,
            "hypothesis": ["zwierzę biega", "kot je", "ptak stoi"] * 2,
            "label": [0, 1, 2] * 2,
        }
    )
    model = TfidfLogRegBaseline(mode="pair", dataset_id="cdsc_e", min_df=1).fit(
        frame,
        label_names=get_dataset("cdsc_e").label_names,
    )
    for block in _analyze_model(model)["classes"].values():
        shares = block["segment_abs_share_all"]
        assert shares["premise"] > 0 and shares["hypothesis"] > 0
        assert abs(sum(shares.values()) - 1) < 1e-10
