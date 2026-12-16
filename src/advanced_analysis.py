"""Robustness, sensitivity, ablation and score-decile qualification analysis."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit import LogisticRegressionGD, evaluate, fairness_weights, generate_candidates

ROOT = Path(__file__).resolve().parents[1]

FEATURE_SETS = {
    "Naive historical model": [
        "female", "low_ses", "kyrgyz_dominant", "career_gap", "prestige_university",
        "skills_score", "experience_years", "education_years", "english_score", "job_relevance",
    ],
    "Blind model": [
        "low_ses", "kyrgyz_dominant", "career_gap", "prestige_university",
        "skills_score", "experience_years", "education_years", "english_score", "job_relevance",
    ],
    "Direct-proxy-reduced model": [
        "skills_score", "experience_years", "education_years", "english_score", "job_relevance",
    ],
    "Reweighted direct-proxy-reduced model": [
        "skills_score", "experience_years", "education_years", "english_score", "job_relevance",
    ],
}


def split(df: pd.DataFrame, seed: int = 99) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    return df.iloc[idx[:8000]].reset_index(drop=True), df.iloc[idx[8000:]].reset_index(drop=True)


def train_scores(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    scores = {}
    for name, features in FEATURE_SETS.items():
        model = LogisticRegressionGD()
        weights = fairness_weights(train) if name.startswith("Reweighted") else None
        model.fit(
            train[features].to_numpy(float),
            train["historical_shortlisted"].to_numpy(float),
            sample_weight=weights,
        )
        scores[name] = model.predict_proba(test[features].to_numpy(float))
    return scores


def sensitivity_grid() -> pd.DataFrame:
    rows = []
    for bias_scale in [0.0, 0.5, 1.0, 1.5]:
        for proxy_strength in [0.0, 0.5, 1.0, 1.5]:
            df = generate_candidates(seed=20261216, bias_scale=bias_scale, proxy_strength=proxy_strength)
            train, test = split(df)
            scores = train_scores(train, test)
            for model_name, score in scores.items():
                metrics = evaluate(test, score)
                rows.append(
                    {
                        "bias_scale": bias_scale,
                        "proxy_strength": proxy_strength,
                        "model": model_name,
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def seed_robustness() -> pd.DataFrame:
    rows = []
    for seed in range(20261216, 20261226):
        df = generate_candidates(seed=seed)
        train, test = split(df, seed=seed)
        scores = train_scores(train, test)
        for model_name, score in scores.items():
            metrics = evaluate(test, score)
            rows.append({"seed": seed, "model": model_name, **metrics})
    return pd.DataFrame(rows)


def threshold_robustness() -> pd.DataFrame:
    df = generate_candidates()
    train, test = split(df)
    scores = train_scores(train, test)
    rows = []
    for top_share in [0.05, 0.10, 0.20, 0.30, 0.50]:
        for model_name, score in scores.items():
            metrics = evaluate(test, score, top_share=top_share)
            rows.append({"top_share": top_share, "model": model_name, **metrics})
    return pd.DataFrame(rows)


def feature_ablation() -> pd.DataFrame:
    df = generate_candidates()
    train, test = split(df)
    base_features = FEATURE_SETS["Naive historical model"]
    rows = []
    variants = {"All features": base_features}
    for feature in ["female", "career_gap", "low_ses", "kyrgyz_dominant", "prestige_university"]:
        variants[f"Remove {feature}"] = [f for f in base_features if f != feature]
    variants["Remove all proxies"] = FEATURE_SETS["Direct-proxy-reduced model"]
    for name, features in variants.items():
        model = LogisticRegressionGD().fit(
            train[features].to_numpy(float),
            train["historical_shortlisted"].to_numpy(float),
        )
        score = model.predict_proba(test[features].to_numpy(float))
        rows.append({"variant": name, **evaluate(test, score)})
    return pd.DataFrame(rows)


def qualification_decile_table() -> pd.DataFrame:
    df = generate_candidates()
    train, test = split(df)
    scores = train_scores(train, test)
    rows = []
    for model_name, score in scores.items():
        bins = pd.qcut(score, 10, duplicates="drop")
        frame = pd.DataFrame(
            {
                "bin": bins,
                "score": score,
                "qualified": test["qualified"].to_numpy(),
                "female": test["female"].to_numpy(),
            }
        )
        grouped = frame.groupby("bin", observed=True)
        for decile, (_, group) in enumerate(grouped, start=1):
            rows.append(
                {
                    "model": model_name,
                    "decile": decile,
                    "mean_score": group["score"].mean(),
                    "qualified_rate": group["qualified"].mean(),
                    "female_share": group["female"].mean(),
                    "n": len(group),
                }
            )
    return pd.DataFrame(rows)


def training_only_threshold_sensitivity() -> pd.DataFrame:
    """Redefine qualified status from the training latent-quality threshold."""
    df = generate_candidates()
    train, test = split(df)
    scores = train_scores(train, test)
    threshold = float(np.quantile(train["latent_quality"], 0.72))
    rows = []
    for specification, frame in [
        ("Full-sample threshold", test),
        ("Training-only threshold", test.assign(qualified=(test["latent_quality"] > threshold).astype(int))),
    ]:
        for model_name, score in scores.items():
            rows.append(
                {
                    "specification": specification,
                    "model": model_name,
                    "qualified_threshold": threshold if specification.startswith("Training") else float(np.quantile(df["latent_quality"], 0.72)),
                    "test_qualified_rate": float(frame["qualified"].mean()),
                    **evaluate(frame, score),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)

    sensitivity = sensitivity_grid()
    seeds = seed_robustness()
    thresholds = threshold_robustness()
    ablation = feature_ablation()
    qualification_deciles = qualification_decile_table()
    threshold_sensitivity = training_only_threshold_sensitivity()

    sensitivity.to_csv(ROOT / "reports" / "sensitivity_grid.csv", index=False)
    seeds.to_csv(ROOT / "reports" / "seed_robustness.csv", index=False)
    thresholds.to_csv(ROOT / "reports" / "threshold_robustness.csv", index=False)
    ablation.to_csv(ROOT / "reports" / "feature_ablation.csv", index=False)
    qualification_deciles.to_csv(ROOT / "reports" / "qualification_by_score_decile.csv", index=False)
    threshold_sensitivity.to_csv(ROOT / "reports" / "training_only_threshold_sensitivity.csv", index=False)

    seed_summary = (
        seeds.groupby("model")[
            ["selection_rate_ratio_female_male", "auc_vs_qualified", "equal_opportunity_gap"]
        ]
        .agg(["mean", "std", "min", "max"])
    )
    seed_summary.to_csv(ROOT / "reports" / "seed_robustness_summary.csv")

    # Sensitivity heatmap for the blind model, where proxy pathways are central.
    blind = sensitivity[sensitivity["model"] == "Blind model"].pivot(
        index="bias_scale", columns="proxy_strength", values="selection_rate_ratio_female_male"
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    image = ax.imshow(blind.to_numpy(), vmin=0.45, vmax=1.05, cmap="RdYlGn")
    ax.set_xticks(range(len(blind.columns)), blind.columns)
    ax.set_yticks(range(len(blind.index)), blind.index)
    ax.set_xlabel("Proxy strength")
    ax.set_ylabel("Historical bias scale")
    ax.set_title("Blind model female-to-male selection-rate ratio")
    for i in range(blind.shape[0]):
        for j in range(blind.shape[1]):
            ax.text(j, i, f"{blind.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=ax, label="Selection-rate ratio")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "sensitivity_heatmap_blind_model.png", dpi=200)
    plt.close(fig)

    # Threshold robustness.
    fig, ax = plt.subplots(figsize=(8, 5))
    for model_name, group in thresholds.groupby("model"):
        ax.plot(group["top_share"], group["selection_rate_ratio_female_male"], marker="o", label=model_name)
    ax.axhline(1.0, linestyle="--", linewidth=1)
    ax.set_xlabel("Share selected for interview")
    ax.set_ylabel("Female-to-male selection-rate ratio")
    ax.set_title("Selection disparity across ranking thresholds")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "threshold_robustness.png", dpi=200)
    plt.close(fig)

    # Ablation chart.
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(ablation["variant"], ablation["selection_rate_ratio_female_male"])
    ax.axvline(1.0, linestyle="--", linewidth=1)
    ax.set_xlabel("Female-to-male selection-rate ratio")
    ax.set_title("Feature ablation in the naive historical model")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "feature_ablation.png", dpi=200)
    plt.close(fig)

    summary = {
        "seed_robustness": {
            model: {
                "selection_ratio_mean": float(group["selection_rate_ratio_female_male"].mean()),
                "selection_ratio_sd": float(group["selection_rate_ratio_female_male"].std()),
                "auc_mean": float(group["auc_vs_qualified"].mean()),
                "equal_opportunity_gap_mean": float(group["equal_opportunity_gap"].mean()),
            }
            for model, group in seeds.groupby("model")
        },
        "ablation": ablation.to_dict(orient="records"),
    }
    with open(ROOT / "reports" / "advanced_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(seed_summary)
    print("\nAblation")
    print(ablation[["variant", "selection_rate_ratio_female_male", "auc_vs_qualified"]].to_string(index=False))


if __name__ == "__main__":
    main()
