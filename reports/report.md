# Candidate Ranking Bias Audit - Synthetic Simulation Report

## Research question

How can historical hiring labels, proxy variables and model-design choices produce gender disparities in AI-assisted candidate ranking, and which mitigation strategies reduce those disparities while preserving ranking quality?

## Design

The simulation generates 12,000 synthetic early-career candidates. Latent qualification depends on skills, experience, education, English score and job relevance. Historical shortlisting depends on latent quality plus penalties for female gender, career gap, low socioeconomic status and Kyrgyz-dominant language background, and a premium for university prestige. Four logistic-regression ranking models are trained on 8,000 candidates and evaluated on 4,000 held-out candidates. The top 20% of ranked candidates are treated as selected for interview.

## Headline results

- Naive historical model female-to-male selection-rate ratio - 0.506 with bootstrap 95% interval 0.442 to 0.580.
- Reweighted direct-proxy-reduced model female-to-male selection-rate ratio - 0.991 with bootstrap 95% interval 0.866 to 1.123.
- Naive model AUC against the binary qualified indicator - 0.886. Reweighted model AUC - 0.928.
- Naive model equal-opportunity gap - -0.267. Reweighted model equal-opportunity gap - 0.004.
- Counterfactual audit, female candidates, naive model - gender flip only 0.088 probability points, career-gap removal only 0.022, combined intervention 0.113, holding other observed features fixed.

## Interpretation

Removing the gender variable alone leaves proxy pathways through career gap, socioeconomic status, language background and university prestige. Direct-proxy reduction plus gender-by-label reweighting moves selection closer to parity in this simulation. The relevant policy question is therefore broader than whether gender is an explicit input. Employers and platforms need stage-specific audits of labels, features, ranking thresholds and human override.

## Limitations

All candidates and outcomes are synthetic. Latent qualification is known in the simulation and unobserved in real hiring. Historical bias parameters are assumptions chosen to study mechanisms. Results cannot estimate discrimination in Kyrgyzstan or evaluate any real employer or platform. Real deployment requires consented outcome data, legal review, domain validation, intersectional monitoring and candidate contestation routes.

## Reproducibility

Run `python src/audit.py`. The seed is fixed at 20261216. Outputs are written to `data`, `reports` and `figures`.
