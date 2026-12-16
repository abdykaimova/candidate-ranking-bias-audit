import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from advanced_analysis import FEATURE_SETS, sensitivity_grid, seed_robustness
from audit import (
    LogisticRegressionGD,
    auc_score,
    bootstrap_ratio,
    evaluate,
    fairness_weights,
    generate_candidates,
)


def test_generation_is_reproducible():
    a = generate_candidates(n=200, seed=1)
    b = generate_candidates(n=200, seed=1)
    assert a.equals(b)


def test_auc_perfect_ranking():
    y = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.8, 0.9])
    assert auc_score(y, score) == 1.0


def test_evaluate_returns_ratio():
    df = generate_candidates(n=1000, seed=2)
    metrics = evaluate(df, df["latent_quality"].to_numpy())
    assert metrics["selection_rate_ratio_female_male"] > 0


def test_fairness_weights_balance_cells_and_normalise():
    df = generate_candidates(n=2000, seed=3)
    weights = fairness_weights(df)
    weighted = df.assign(weight=weights)
    cell_totals = weighted.groupby(["female", "historical_shortlisted"])["weight"].sum()
    assert np.allclose(cell_totals, len(df) / 4)
    assert np.isclose((weights / weights.mean()).mean(), 1.0)


def test_reweighted_prediction_features_exclude_gender():
    features = FEATURE_SETS["Reweighted direct-proxy-reduced model"]
    assert "female" not in features
    assert not {"low_ses", "kyrgyz_dominant", "career_gap", "prestige_university"} & set(features)


def test_top_share_selection_and_precision_label():
    df = generate_candidates(n=1000, seed=4)
    score = np.linspace(0, 1, len(df))
    metrics = evaluate(df, score, top_share=0.10)
    selected_rate = (
        metrics["selection_rate_female"] * df["female"].mean()
        + metrics["selection_rate_male"] * (1 - df["female"].mean())
    )
    assert 0.09 <= selected_rate <= 0.11
    assert "precision_at_selected_share" in metrics
    assert "precision_at_top20" not in metrics


def test_equal_opportunity_calculation():
    df = pd.DataFrame(
        {
            "female": [1, 1, 0, 0, 1, 0],
            "qualified": [1, 1, 1, 1, 0, 0],
        }
    )
    metrics = evaluate(df, np.array([0.9, 0.1, 0.85, 0.8, 0.2, 0.3]), top_share=0.50)
    assert metrics["tpr_female"] == 0.5
    assert metrics["tpr_male"] == 1.0
    assert metrics["equal_opportunity_gap"] == -0.5


def test_counterfactual_interventions_are_separable():
    df = generate_candidates(n=3000, seed=5)
    features = FEATURE_SETS["Naive historical model"]
    model = LogisticRegressionGD(epochs=200).fit(
        df[features].to_numpy(float), df["historical_shortlisted"].to_numpy(float)
    )
    female = df["female"].to_numpy() == 1
    baseline = model.predict_proba(df[features].to_numpy(float))[female]
    gains = {}
    for name, changes in {
        "gender": {"female": 1 - df["female"]},
        "gap": {"career_gap": 0},
        "combined": {"female": 1 - df["female"], "career_gap": 0},
    }.items():
        frame = df.copy()
        for column, values in changes.items():
            frame[column] = values
        gains[name] = model.predict_proba(frame[features].to_numpy(float))[female].mean() - baseline.mean()
    assert set(gains) == {"gender", "gap", "combined"}
    assert gains["combined"] > gains["gender"]


def test_bootstrap_is_reproducible():
    df = generate_candidates(n=1000, seed=6)
    score = df["latent_quality"].to_numpy()
    assert bootstrap_ratio(df, score, reps=50, seed=7) == bootstrap_ratio(df, score, reps=50, seed=7)


def test_sensitivity_grid_is_complete():
    grid = sensitivity_grid()
    assert len(grid) == 64
    assert grid.groupby("model").size().eq(16).all()


def test_seed_robustness_has_ten_seeds_per_model():
    seeds = seed_robustness()
    assert seeds.groupby("model")["seed"].nunique().eq(10).all()


def test_qualification_decile_report_shape():
    report = pd.read_csv(ROOT / "reports" / "qualification_by_score_decile.csv")
    assert report.groupby("model").size().eq(10).all()
    assert {"mean_score", "qualified_rate", "female_share", "n"} <= set(report.columns)


def test_training_only_threshold_report():
    report = pd.read_csv(ROOT / "reports" / "training_only_threshold_sensitivity.csv")
    assert set(report["specification"]) == {"Full-sample threshold", "Training-only threshold"}
    ratios = report.pivot(index="model", columns="specification", values="selection_rate_ratio_female_male")
    assert np.allclose(ratios["Full-sample threshold"], ratios["Training-only threshold"])


def test_report_matches_manuscript_headlines():
    metrics = pd.read_csv(ROOT / "reports" / "model_metrics.csv", index_col=0)
    manuscript = (ROOT / "manuscript" / "manuscript.md").read_text()
    for model in ["Naive historical model", "Reweighted direct-proxy-reduced model"]:
        ratio = metrics.loc[model, "selection_rate_ratio_female_male"]
        assert f"{ratio:.3f}" in manuscript
