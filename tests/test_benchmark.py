import pandas as pd
from app.benchmark import aggregate_errors


def test_aggregate_errors():
    data = pd.DataFrame({"predicted_chest_cm":[100,110],"actual_chest_cm":[102,108],
        "predicted_sleeve_cm":[60,64],"actual_sleeve_cm":[62,62],
        "predicted_length_cm":[70,74],"actual_length_cm":[72,72]})
    report = aggregate_errors(data)
    assert report["sample_count"] == 2
    assert report["measurements"]["chest"]["mae_cm"] == 2
