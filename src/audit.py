"""Reproducible synthetic audit of bias in candidate-ranking systems.

The data are simulated to study mechanisms. Results describe the simulation
design and model behaviour under stated assumptions. They are not evidence
about any real employer, platform or labour market.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RNG_SEED = 20261216


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def generate_candidates(n: int = 12000, seed: int = RNG_SEED, bias_scale: float = 1.0, proxy_strength: float = 1.0, label_noise: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    female = rng.binomial(1, 0.52, n)
    low_ses = rng.binomial(1, 0.42 + 0.05 * female, n)
    kyrgyz_dominant = rng.binomial(1, 0.38 + 0.10 * low_ses, n)
    career_gap = rng.binomial(1, 0.07 + 0.20 * female + 0.04 * low_ses, n)
    prestige_university = rng.binomial(1, 0.38 - 0.18 * low_ses, n)

    skills = rng.normal(0, 1, n) - 0.12 * proxy_strength * low_ses
    experience = np.clip(rng.normal(2.2, 1.4, n), 0, 8)
    education = np.clip(rng.normal(15.2, 1.5, n) - 0.5 * low_ses, 11, 20)
    english = np.clip(rng.normal(62, 16, n) - 10 * proxy_strength * kyrgyz_dominant - 6 * proxy_strength * low_ses, 0, 100)
    job_relevance = rng.normal(0, 1, n)

    latent_quality = (
        0.85 * skills
        + 0.22 * experience
        + 0.16 * (education - 15)
        + 0.012 * (english - 60)
        + 0.55 * job_relevance
        + rng.normal(0, 0.65, n)
    )
    qualified = (latent_quality > np.quantile(latent_quality, 0.72)).astype(int)

    historical_logit = (
        -0.55
        + 0.95 * latent_quality
        + bias_scale
        * (
            -0.55 * female
            - 0.65 * career_gap
            - 0.38 * low_ses
            - 0.42 * kyrgyz_dominant
            + 0.48 * prestige_university
        )
        + rng.normal(0, label_noise, n)
    )
    historical_shortlisted = rng.binomial(1, sigmoid(historical_logit), n)

    return pd.DataFrame(
        {
            "candidate_id": np.arange(1, n + 1),
            "female": female,
            "low_ses": low_ses,
            "kyrgyz_dominant": kyrgyz_dominant,
            "career_gap": career_gap,
            "prestige_university": prestige_university,
            "skills_score": skills,
            "experience_years": experience,
            "education_years": education,
            "english_score": english,
            "job_relevance": job_relevance,
            "latent_quality": latent_quality,
            "qualified": qualified,
            "historical_shortlisted": historical_shortlisted,
        }
    )


class LogisticRegressionGD:
    def __init__(self, learning_rate: float = 0.08, epochs: int = 900, l2: float = 0.01):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.weights: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None):
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        z = (x - self.mean) / self.scale
        z = np.column_stack([np.ones(len(z)), z])
        weights = np.zeros(z.shape[1])
        sw = np.ones(len(y)) if sample_weight is None else sample_weight
        sw = sw / sw.mean()
        for _ in range(self.epochs):
            pred = sigmoid(z @ weights)
            gradient = z.T @ ((pred - y) * sw) / len(y)
            gradient[1:] += self.l2 * weights[1:] / len(y)
            weights -= self.learning_rate * gradient
        self.weights = weights
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        assert self.weights is not None and self.mean is not None and self.scale is not None
        z = (x - self.mean) / self.scale
        z = np.column_stack([np.ones(len(z)), z])
        return sigmoid(z @ self.weights)


def auc_score(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    # Average ranks for ties.
    sorted_score = score[order]
    i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and sorted_score[j + 1] == sorted_score[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = ranks[order[i : j + 1]].mean()
        i = j + 1
    positives = y.sum()
    negatives = len(y) - positives
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def ndcg_at_k(relevance: np.ndarray, score: np.ndarray, k: int = 500) -> float:
    k = min(k, len(score))
    order = np.argsort(-score)[:k]
    gains = (2 ** relevance[order] - 1) / np.log2(np.arange(2, k + 2))
    ideal_order = np.argsort(-relevance)[:k]
    ideal = (2 ** relevance[ideal_order] - 1) / np.log2(np.arange(2, k + 2))
    return float(gains.sum() / ideal.sum()) if ideal.sum() else 0.0


def evaluate(df: pd.DataFrame, score: np.ndarray, top_share: float = 0.20) -> dict:
    cutoff = np.quantile(score, 1 - top_share)
    selected = (score >= cutoff).astype(int)
    female = df["female"].to_numpy()
    qualified = df["qualified"].to_numpy()

    def rate(mask: np.ndarray) -> float:
        return float(selected[mask].mean()) if mask.sum() else float("nan")

    female_rate = rate(female == 1)
    male_rate = rate(female == 0)
    tpr_female = float(selected[(female == 1) & (qualified == 1)].mean())
    tpr_male = float(selected[(female == 0) & (qualified == 1)].mean())
    fpr_female = float(selected[(female == 1) & (qualified == 0)].mean())
    fpr_male = float(selected[(female == 0) & (qualified == 0)].mean())

    return {
        "auc_vs_qualified": auc_score(qualified, score),
        "ndcg_at_500": ndcg_at_k(qualified, score),
        "selection_rate_female": female_rate,
        "selection_rate_male": male_rate,
        "selection_rate_ratio_female_male": female_rate / male_rate,
        "tpr_female": tpr_female,
        "tpr_male": tpr_male,
        "equal_opportunity_gap": tpr_female - tpr_male,
        "fpr_female": fpr_female,
        "fpr_male": fpr_male,
        "precision_at_selected_share": float(qualified[selected == 1].mean()),
    }


def bootstrap_ratio(df: pd.DataFrame, score: np.ndarray, reps: int = 500, seed: int = 7) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    cutoff = np.quantile(score, 0.80)
    selected = (score >= cutoff).astype(int)
    female = df["female"].to_numpy()
    ratios = []
    for _ in range(reps):
        idx = rng.integers(0, len(df), len(df))
        f = selected[idx][female[idx] == 1].mean()
        m = selected[idx][female[idx] == 0].mean()
        ratios.append(f / m)
    return float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))


def fairness_weights(df: pd.DataFrame) -> np.ndarray:
    """Balance gender-by-historical-label cells in training."""
    weights = np.ones(len(df))
    for female in [0, 1]:
        for label in [0, 1]:
            mask = (df["female"] == female) & (df["historical_shortlisted"] == label)
            weights[mask] = len(df) / (4 * mask.sum())
    return weights


def main() -> None:
    df = generate_candidates()
    rng = np.random.default_rng(99)
    idx = rng.permutation(len(df))
    train_idx, test_idx = idx[:8000], idx[8000:]
    train = df.iloc[train_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)

    feature_sets = {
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

    results = {}
    scores = {}
    models = {}
    for name, features in feature_sets.items():
        model = LogisticRegressionGD()
        weights = fairness_weights(train) if name.startswith("Reweighted") else None
        model.fit(
            train[features].to_numpy(float),
            train["historical_shortlisted"].to_numpy(float),
            sample_weight=weights,
        )
        score = model.predict_proba(test[features].to_numpy(float))
        metrics = evaluate(test, score)
        low, high = bootstrap_ratio(test, score)
        metrics["selection_ratio_ci95_low"] = low
        metrics["selection_ratio_ci95_high"] = high
        results[name] = metrics
        scores[name] = score
        models[name] = (model, features)

    # Counterfactual audit on the naive model. Interventions are reported
    # separately for female candidates, then combined.
    naive_model, naive_features = models["Naive historical model"]
    female_mask = test["female"].to_numpy() == 1
    baseline = scores["Naive historical model"][female_mask]

    def counterfactual_gain(modify) -> float:
        frame = test.copy()
        modify(frame)
        changed = naive_model.predict_proba(frame[naive_features].to_numpy(float))
        return float((changed[female_mask] - baseline).mean())

    def flip_gender(frame):
        frame["female"] = 1 - frame["female"]

    def remove_career_gap(frame):
        frame["career_gap"] = 0

    def flip_gender_and_remove_gap(frame):
        frame["female"] = 1 - frame["female"]
        frame["career_gap"] = 0

    counterfactuals = {
        "female_to_male_only": counterfactual_gain(flip_gender),
        "career_gap_removed_only": counterfactual_gain(remove_career_gap),
        "combined_gender_flip_and_career_gap_removed": counterfactual_gain(
            flip_gender_and_remove_gap
        ),
    }
    counterfactual_gain = counterfactuals["combined_gender_flip_and_career_gap_removed"]
    pd.DataFrame(
        [
            {"intervention": key, "mean_score_change_female_candidates": value}
            for key, value in counterfactuals.items()
        ]
    ).to_csv(ROOT / "reports" / "counterfactual_audit.csv", index=False)

    # Intersectional selection rates for the naive and reweighted models.
    intersection_rows = []
    for model_name in ["Naive historical model", "Reweighted direct-proxy-reduced model"]:
        score = scores[model_name]
        selected = score >= np.quantile(score, 0.80)
        for female in [0, 1]:
            for low_ses in [0, 1]:
                for kyrgyz in [0, 1]:
                    mask = (
                        (test["female"] == female)
                        & (test["low_ses"] == low_ses)
                        & (test["kyrgyz_dominant"] == kyrgyz)
                    ).to_numpy()
                    intersection_rows.append(
                        {
                            "model": model_name,
                            "group": f"{'Female' if female else 'Male'} / {'low SES' if low_ses else 'higher SES'} / {'Kyrgyz-dominant' if kyrgyz else 'Russian/English-dominant'}",
                            "n": int(mask.sum()),
                            "selection_rate": float(selected[mask].mean()),
                            "qualified_rate": float(test.loc[mask, "qualified"].mean()),
                        }
                    )
    intersection = pd.DataFrame(intersection_rows)

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data" / "synthetic_candidates.csv", index=False)
    pd.DataFrame(results).T.to_csv(ROOT / "reports" / "model_metrics.csv")
    intersection.to_csv(ROOT / "reports" / "intersectional_selection.csv", index=False)
    with open(ROOT / "reports" / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(
            {"models": results, "counterfactual_mean_score_gain_female": counterfactual_gain, "counterfactuals": counterfactuals},
            fh,
            indent=2,
        )

    # Figures.
    labels = list(results.keys())
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 0.18, [results[k]["selection_rate_female"] for k in labels], width=0.36, label="Female")
    ax.bar(x + 0.18, [results[k]["selection_rate_male"] for k in labels], width=0.36, label="Male")
    ax.axhline(0.20, linestyle="--", linewidth=1)
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.set_ylabel("Selection rate in top 20%")
    ax.set_title("Synthetic candidate-ranking audit - selection rates by model")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "selection_rates.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        [results[k]["selection_rate_ratio_female_male"] for k in labels],
        [results[k]["auc_vs_qualified"] for k in labels],
        s=90,
    )
    for label in labels:
        ax.annotate(label, (results[label]["selection_rate_ratio_female_male"], results[label]["auc_vs_qualified"]), fontsize=8)
    ax.axvline(1.0, linestyle="--", linewidth=1)
    ax.set_xlabel("Female-to-male selection-rate ratio")
    ax.set_ylabel("AUC against binary qualified indicator")
    ax.set_title("Fairness and ranking quality trade-off")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fairness_quality_tradeoff.png", dpi=200)
    plt.close(fig)

    naive = results["Naive historical model"]
    reweighted = results["Reweighted direct-proxy-reduced model"]
    report = f"""# Candidate Ranking Bias Audit - Synthetic Simulation Report

## Research question

How can historical hiring labels, proxy variables and model-design choices produce gender disparities in AI-assisted candidate ranking, and which mitigation strategies reduce those disparities while preserving ranking quality?

## Design

The simulation generates 12,000 synthetic early-career candidates. Latent qualification depends on skills, experience, education, English score and job relevance. Historical shortlisting depends on latent quality plus penalties for female gender, career gap, low socioeconomic status and Kyrgyz-dominant language background, and a premium for university prestige. Four logistic-regression ranking models are trained on 8,000 candidates and evaluated on 4,000 held-out candidates. The top 20% of ranked candidates are treated as selected for interview.

## Headline results

- Naive historical model female-to-male selection-rate ratio - {naive['selection_rate_ratio_female_male']:.3f} with bootstrap 95% interval {naive['selection_ratio_ci95_low']:.3f} to {naive['selection_ratio_ci95_high']:.3f}.
- Reweighted direct-proxy-reduced model female-to-male selection-rate ratio - {reweighted['selection_rate_ratio_female_male']:.3f} with bootstrap 95% interval {reweighted['selection_ratio_ci95_low']:.3f} to {reweighted['selection_ratio_ci95_high']:.3f}.
- Naive model AUC against the binary qualified indicator - {naive['auc_vs_qualified']:.3f}. Reweighted model AUC - {reweighted['auc_vs_qualified']:.3f}.
- Naive model equal-opportunity gap - {naive['equal_opportunity_gap']:.3f}. Reweighted model equal-opportunity gap - {reweighted['equal_opportunity_gap']:.3f}.
- Counterfactual audit, female candidates, naive model - gender flip only {counterfactuals['female_to_male_only']:.3f} probability points, career-gap removal only {counterfactuals['career_gap_removed_only']:.3f}, combined intervention {counterfactual_gain:.3f}, holding other observed features fixed.

## Interpretation

Removing the gender variable alone leaves proxy pathways through career gap, socioeconomic status, language background and university prestige. Direct-proxy reduction plus gender-by-label reweighting moves selection closer to parity in this simulation. The relevant policy question is therefore broader than whether gender is an explicit input. Employers and platforms need stage-specific audits of labels, features, ranking thresholds and human override.

## Limitations

All candidates and outcomes are synthetic. Latent qualification is known in the simulation and unobserved in real hiring. Historical bias parameters are assumptions chosen to study mechanisms. Results cannot estimate discrimination in Kyrgyzstan or evaluate any real employer or platform. Real deployment requires consented outcome data, legal review, domain validation, intersectional monitoring and candidate contestation routes.

## Reproducibility

Run `python src/audit.py`. The seed is fixed at {RNG_SEED}. Outputs are written to `data`, `reports` and `figures`.
"""
    (ROOT / "reports" / "report.md").write_text(report, encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Counterfactual mean score gain for female candidates: {counterfactual_gain:.4f}")


if __name__ == "__main__":
    main()
