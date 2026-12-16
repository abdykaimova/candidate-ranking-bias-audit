# Methodology

## Simulation logic

Latent qualification is a function of skills, experience, education, English score, job relevance and noise. Historical shortlisting is generated from latent quality plus penalties for female gender, career gap, low socioeconomic status and Kyrgyz-dominant language background, plus a premium for university prestige.

The design separates three objects that real hiring systems often blur together - candidate qualification, historical employer decisions and model predictions trained on those decisions.

## Models

1. Naive historical model - all observed features, including gender and proxies.
2. Blind model - gender removed, proxies retained.
3. Direct-proxy-reduced model - skills, experience, education, English score and job relevance.
4. Reweighted direct-proxy-reduced model - direct-proxy-reduced features with training weights balancing gender-by-historical-label cells.

All models use logistic regression implemented with NumPy gradient descent, standardised features and L2 regularisation.

## Evaluation

Models rank 4,000 held-out candidates. The top 20% are treated as selected for interview.

Metrics include female and male selection rates, selection-rate ratio, true-positive and false-positive rates against latent qualification, equal-opportunity gap, AUC, NDCG@500, precision in the selected group, bootstrap confidence intervals and intersectional selection rates.

## Counterfactual audit

For female candidates in the held-out set, gender is flipped and career gap is set to zero while other features stay fixed. The mean score change under the naive model measures direct model sensitivity to those inputs within the simulation.

## Assumptions requiring empirical replacement

Bias penalties, qualification weights, group prevalences and label noise are assumptions. A field version must estimate these quantities from consented Kyrgyz data or replace the simulation with observed stage outcomes.
