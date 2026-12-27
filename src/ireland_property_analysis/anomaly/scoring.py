import numpy as np
import pandas as pd

from ireland_property_analysis.anomaly.models import ModelArtifacts


def score_features(features: pd.DataFrame, models_artifacts: ModelArtifacts) -> pd.DataFrame:
    """Score feature rows with the saved detectors using their inference APIs."""
    models = (
        ("KNN", models_artifacts["KNN_estimator"]),
        ("LOF", models_artifacts["LOF_estimator"]),
        ("Isolation Forest", models_artifacts["Isolation_Forest_estimator"]),
        ("ECOD", models_artifacts["ECOD_estimator"]),
    )
    scored = pd.DataFrame(index=features.index)
    flag_columns = []

    for name, model in models:
        score_column = f"{name}_score"
        flag_column = f"{name}_flag"
        scored[score_column] = model.decision_function(features)
        scored[flag_column] = np.asarray(model.predict(features), dtype=bool)
        flag_columns.append(flag_column)

    scored["models_flagging"] = scored[flag_columns].sum(axis=1)
    return scored
