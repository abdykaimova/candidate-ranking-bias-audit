# Candidate Ranking Bias Audit

A reproducible Python simulation examining how historical hiring labels, proxy variables and mitigation choices can produce gender disparities in AI-assisted candidate ranking.

This project sits within **Computational Social Science applied to Labour-Market Inequality**. It is a methods and mechanism study using synthetic data. It does not estimate discrimination by any real employer, platform or labour market.

## Research question

How can historical hiring labels, proxy variables and model-design choices produce gender disparities in AI-assisted candidate ranking, and which mitigation strategies reduce those disparities while preserving ranking quality?

## What the project does

- Generates 12,000 synthetic early-career candidates with qualifications, gender, socioeconomic status, language background, career gap and university prestige.
- Creates historical shortlisting labels with explicit bias parameters.
- Trains four ranking models - naive historical, gender-blind, direct-proxy-reduced and reweighted direct-proxy-reduced.
- Evaluates top-20% selection rates, female-to-male selection-rate ratios, equal-opportunity gaps, AUC, NDCG@500 and precision.
- Runs a counterfactual audit flipping gender and career-gap status while holding other features fixed.
- Reports intersectional selection rates by gender, socioeconomic status and language background.
- Uses bootstrap intervals for selection-rate ratios.

## Run

```bash
python -m pip install -r requirements.txt
python src/audit.py
python src/advanced_analysis.py
python -m pytest tests -q
```

Outputs appear in `data`, `reports` and `figures`.

## Repository map

- `src/audit.py` - data generation, model training, evaluation, figures and report generation.
- `src/advanced_analysis.py` - sensitivity grids, seed robustness, threshold analysis, feature ablation and calibration.
- `manuscript/manuscript.md` - submission manuscript draft for supervisor review.
- `manuscript/mend_the_gap_abstract.md` - one-page workshop extended abstract draft.
- `docs/methodology.md` - design, variables, metrics and assumptions.
- `docs/data_dictionary.md` - synthetic data fields.
- `docs/limitations.md` - interpretation limits and responsible-use requirements.
- `reports/report.md` - generated findings.
- `reports/model_metrics.csv` - model comparison table.
- `reports/intersectional_selection.csv` - subgroup selection rates.
- `figures` - publication-ready charts.

## Next empirical step

Replace simulation assumptions with consented Kyrgyz field data, employer or platform stage outcomes, public job-advertisement data and qualitative evidence on consultation and contestation. The simulation provides the audit architecture and hypotheses for that empirical study.

## Author

Aizirek Abdykaimova, American University of Central Asia. ORCID - https://orcid.org/0009-0005-1331-8645
