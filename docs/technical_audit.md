# Technical Audit - Implementation Against Manuscript

Date - 16 December 2026. Scope - src/audit.py, src/advanced_analysis.py, reports and manuscript claims.

## Confirmed implementation

- Data generation uses NumPy default_rng seed 20261216, n = 12,000.
- Train-test split uses permutation seed 99, 8,000 train and 4,000 held out.
- Qualified indicator equals latent qualification above the full-sample 72nd percentile.
- AUC and NDCG use the binary qualified indicator. Manuscript wording corrected from latent qualification to binary qualified indicator.
- Reweighting uses gender-by-historical-label training cells with weight N_train / (4 x cell count), normalised to mean one in fitting. Gender is absent from prediction features and present in preprocessing. Manuscript now states the pipeline is gender-aware in training.
- Counterfactuals now report gender flip only, career-gap removal only and the combined intervention separately.
- Bootstrap intervals resample held-out candidates 500 times with seed 7 and hold model scores, selected set and cutoff fixed. Manuscript table note states this conditioning.
- Logistic regression uses full-batch gradient descent, learning rate 0.08, 900 epochs, training-set standardisation and L2 penalty 0.01 on non-intercept weights divided by training size in the gradient.

## Issues found and resolved in manuscript

1. AUC outcome was ambiguous. Resolved with binary qualified indicator definition.
2. Combined counterfactual could not attribute effects. Resolved with three interventions.
3. Reweighting could be misread as fully gender-blind. Resolved with formula and training-versus-prediction distinction.
4. Numerical evidence was partly qualitative. Resolved with Tables 1 to 7.
5. Data-generating process lacked exact specification. Resolved with Appendix A.

## Remaining reviewer risks

- Qualified threshold is computed on the full simulated sample before splitting. Prevalence is fixed by construction and the threshold uses held-out latent values only to define the evaluation benchmark. A stricter design would fix a population threshold in advance or compute it from training data and apply it to held-out candidates.
- Historical bias parameters are assumptions with no empirical calibration.
- Logistic regression may understate nonlinear proxy reconstruction.
- Bootstrap intervals condition on fitted scores and cutoff and exclude training and data-generation uncertainty. Ten-seed robustness partly addresses simulation uncertainty.
- Gender is binary in the simulation.
- External academic review and author AI-use disclosure remain outstanding.
