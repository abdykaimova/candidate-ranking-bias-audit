# Analysis Plan and Preregistration Draft

Status - draft for supervisor review before empirical fieldwork. The synthetic simulation is a mechanism study and hypothesis generator.

## Primary research question

How do AI-assisted recruitment and candidate-matching systems affect gender disparities in early-career employment opportunities in Kyrgyzstan?

## Hypotheses

H1 - Models trained on historically biased shortlisting labels produce lower female-to-male selection-rate ratios than models trained on qualification-focused features.

H2 - Removing gender alone reduces disparity less than removing gender-linked proxy pathways.

H3 - Direct-proxy reduction and fairness-aware reweighting improve selection-rate parity and equal opportunity with limited ranking-quality loss under the simulation design.

H4 - Disparities are larger at more selective ranking thresholds and for intersectional groups facing combined gender, socioeconomic and language disadvantage.

## Primary outcomes

Female-to-male selection-rate ratio at the top 20% threshold, equal-opportunity gap among qualified candidates, AUC against the binary qualified indicator derived from the 72nd-percentile latent-quality threshold and precision in the selected group.

## Secondary outcomes

NDCG@500, false-positive-rate gap, qualification rates across predicted historical-shortlisting score deciles, intersectional selection rates, counterfactual score change and threshold-specific disparities.

## Robustness checks

Ten simulation seeds, historical-bias scale grid, proxy-strength grid, ranking thresholds from 5% to 50%, feature ablation and bootstrap confidence intervals.

## Interpretation rule

Simulation results support mechanism claims under stated assumptions. Empirical claims about Kyrgyzstan require field data, consent, ethics approval and employer or platform outcome records.
