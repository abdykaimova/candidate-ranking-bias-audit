# When the Label Is the Bias

## Historical Decisions, Proxy Pathways and Gender Disparities in AI-Assisted Candidate Ranking

**Author:** Aizirek Abdykaimova  
**Affiliation:** American University of Central Asia, Business Administration with a concentration in Business Analytics  
**Status:** Version 2.1 working manuscript for supervisor review. Synthetic simulation study.  
**Keywords:** algorithmic hiring, candidate ranking, gender disparities, proxy discrimination, fairness metrics, computational social science, Kyrgyzstan, labour-market inequality

## Abstract

AI-assisted recruitment systems increasingly screen, match and rank candidates before a human decision-maker sees an application. This paper asks how historical hiring labels, proxy variables and model-design choices can produce gender disparities in candidate ranking, and which mitigation strategies reduce those disparities while preserving ranking quality. I build a reproducible simulation of 12,000 synthetic early-career candidates in which latent qualification depends on skills, experience, education, English proficiency and job relevance, while historical shortlisting also reflects penalties associated with female gender, career gaps, low socioeconomic status and Kyrgyz-dominant language background, plus a premium for university prestige. Four logistic-regression ranking models are trained on historical decisions and evaluated on held-out candidates. A naive model using gender and proxy variables selects women at 0.506 times the male rate in the top 20% of rankings. Removing gender alone raises the ratio to 0.883, leaving a measurable proxy pathway. A direct-proxy-reduced and reweighted model reaches 0.991, with AUC against the binary qualified indicator rising from 0.886 to 0.928 and the equal-opportunity gap moving from -0.267 to 0.004. Robustness checks across ten seeds, bias and proxy-strength grids, ranking thresholds and feature ablations support the central mechanism. The results are simulation evidence under stated assumptions. They do not estimate discrimination in Kyrgyzstan. Their contribution is an audit architecture and a set of testable hypotheses for empirical research on AI-assisted recruitment in a small labour market where public baseline evidence remains scarce.

## 1. Introduction

Recruitment is a sequence of filters. A candidate must be visible to an employer, pass an initial screen, enter a shortlist, receive an interview and convert that interview into an offer. AI-assisted systems can enter at each stage through targeted job advertising, CV screening, candidate matching, ranking, automated testing and interview support. Small differences at an early filter can therefore compound before a human decision-maker evaluates the full application.

The central technical problem is the training label. A model trained to reproduce historical shortlisting learns the employer's previous decision rule, including any bias embedded in that rule. Removing a protected attribute from the feature set addresses only direct use of that attribute. Career gaps, language background, socioeconomic signals and university prestige can carry related information into the model. A fairness audit that asks only whether gender was an explicit input can miss the mechanism producing unequal selection.

This paper studies that mechanism in a controlled simulation designed for a future empirical study of early-career employment in Kyrgyzstan. The simulation separates three objects that are difficult to separate in observational hiring data. The first is latent candidate qualification. The second is the historical employer decision used as a training label. The third is the model score learned from that label. Because latent qualification is known inside the simulation, ranking quality and group disparities can be evaluated against a common benchmark.

The paper makes three contributions. First, it provides a transparent audit architecture for candidate-ranking systems, covering labels, features, thresholds, counterfactual sensitivity, intersectional selection and calibration. Second, it quantifies how gender-blind design can leave proxy pathways intact. Third, it translates the simulation into an empirical research design for Kyrgyzstan, where AI recruitment prevalence, employer practices and candidate outcomes remain undocumented in public research.

The argument is deliberately bounded. Synthetic candidates cannot estimate real discrimination. Bias parameters are assumptions, and latent qualification is a modelling construct. The value of the study lies in mechanism identification, methods development and hypothesis generation before field data collection.

## 2. Literature and institutional context

Barocas and Selbst (2016) show how data-mining systems can produce disparate impact through target-variable definition, historical labels, feature selection, proxy variables and masking. A model trained to reproduce past shortlisting learns the decision rule that generated those labels, including any gendered component. Removing gender leaves correlated routes open through career gaps, university prestige, language signals and socioeconomic markers. Suresh and Guttag (2021) widen the account across the machine-learning life cycle, separating historical, representation, measurement, aggregation, learning, evaluation and deployment bias. Mehrabi et al. (2021) provide a taxonomy connecting data, algorithmic and deployment sources of bias with group and individual fairness criteria.

Vendor and funnel studies show why a ranking score cannot be audited in isolation. Raghavan, Barocas, Kleinberg and Levy (2020) find that algorithmic pre-employment assessment vendors often leave prediction targets, training data, validation populations and fairness criteria underspecified. Bogen and Rieke (2018) map hiring tools across sourcing, screening, interviewing and selection, where exclusion can begin through targeted advertisements and keyword filters before ranking. Chen, Ma, Hannak and Wilson (2018) distinguish explicit gender use from gendered rank outcomes in resume search engines. Lambrecht and Tucker (2019) show that cost-optimised advertisement delivery can produce unequal gender exposure before application. Elass, Gauthier, Nozza and Profeta (2026) separate CV-generation bias from evaluation bias in randomised large-language-model audits and show occupation-specific screening effects that pooled averages can hide.

Fairness measurement requires a bundle of metrics. Dwork, Hardt, Pitassi, Reingold and Zemel (2012) formalise individual fairness as similar individuals receiving similar treatment under a task-specific similarity metric. Hardt, Price and Srebro (2016) define equality of opportunity as equal true-positive rates among qualified candidates. Kleinberg, Mullainathan and Raghavan (2017) and Chouldechova (2017) prove that calibration, predictive parity and error-rate balance generally conflict when base rates differ. A defensible candidate-ranking audit therefore reports selection-rate ratios, equal-opportunity gaps, false-negative gaps, precision at shortlist size, rank-quality measures, qualification rates by score decile, intersectional selection and counterfactual sensitivity, with a normative justification for each measure.

Mitigation methods carry limits. Kamiran and Calders (2012) compare suppression, massaging, reweighing and resampling, where reweighing adjusts training weights so group membership and the historical label become statistically independent in weighted data. Direct-proxy reduction can reduce indirect gender signalling while removing job-relevant information or shifting weight onto remaining correlates. Selbst, boyd, Friedler, Venkatasubramanian and Vertesi (2019) warn that fairness belongs to the sociotechnical system around the model, including recruitment institutions, labour law, candidate recourse, employer incentives and worker voice.

Governance frameworks point in the same direction. Regulation (EU) 2024/1689 classifies recruitment and selection AI as high risk under Annex III, point 4(a), covering targeted job advertisements, application filtering and candidate evaluation. The consolidated text checked in December 2026 applies the relevant Annex III duties from 2 December 2027. EU duties serve here as an audit comparator, with Kyrgyz legal duties assessed separately. Doellgast et al. (2025) document social dialogue on AI and algorithmic management, while Gomez Tamayo and Petrelli (2025) connect algorithmic hiring to accountability and inclusive policymaking in ILO evidence.

Central Asian context makes label bias a credible mechanism to test. Sormani, Shaukat and Villalobos Dintrans (2025) report a World Bank survey of 6,000 working-age adults across the Kyrgyz Republic, Tajikistan and Uzbekistan in February and March 2023. In the Kyrgyz survey sample, employment was 61.7% for men and 43.2% for women, with higher survey employment rates than national surveys and therefore a sample caveat. Care responsibilities, gender norms, sectoral segregation, hours, earnings and job flexibility shape participation. The reviewed sources establish mechanisms, metrics, audit designs and governance models. They leave open AI recruitment prevalence, tool types, language performance, candidate experience and stage-specific gender disparities in Kyrgyzstan. That evidence gap defines the contribution space for this simulation and the field study it is designed to precede.

## 3. Research design

### 3.1 Simulation population

The simulation generates 12,000 synthetic early-career candidates. Each candidate has simulated gender, socioeconomic status, language background, career-gap status, university prestige, skills, experience, education, English proficiency and job relevance.

Latent qualification is a function of skills, experience, education, English proficiency, job relevance and noise. Candidates above the 72nd percentile of latent qualification are coded as qualified for evaluation purposes. This threshold creates a known benchmark for true-positive and false-positive rates. It is an evaluation device inside the simulation and carries no claim about real candidate worth.

### 3.2 Historical label generation

Historical shortlisting is generated from latent qualification plus group-linked penalties and premiums. Female gender, career gap, low socioeconomic status and Kyrgyz-dominant language background reduce the historical shortlisting logit. University prestige increases it. The design represents a labour market in which previous employer decisions contain both qualification signals and structural bias.

### 3.3 Ranking models

Four logistic-regression models are trained on 8,000 candidates and evaluated on 4,000 held-out candidates.

1. **Naive historical model.** All observed features, including gender and proxies.
2. **Blind model.** Gender removed, proxies retained.
3. **Direct-proxy-reduced model.** Gender, low socioeconomic status, Kyrgyz-dominant language background, career gap and university prestige removed. Skills, experience, education, English proficiency and job relevance retained. Retained variables still carry residual group information in the data-generating process. Skills and education depend on socioeconomic status, while English proficiency depends on socioeconomic status and language background. The model therefore reduces direct proxy features while leaving embedded pathways in ostensibly job-relevant variables.
4. **Reweighted direct-proxy-reduced model.** Proxy-reduced prediction features with training weights balancing gender-by-historical-label cells. Gender is excluded from the prediction feature set and used only in preprocessing to construct training weights. For training candidate i in gender group g with historical label y, the weight is w_i = N_train / (4 x n_{g,y}), where n_{g,y} is the training count in that gender-by-label cell. Weights are normalised to mean one inside model fitting. The deployed score therefore takes no gender input, while the training procedure is gender-aware. Calling the full pipeline gender-blind would be inaccurate.

Logistic regression is implemented directly with NumPy gradient descent, standardised features and L2 regularisation. The simple model class keeps coefficients and feature pathways interpretable. Ranking performance is evaluated at the top 20% threshold, representing interview selection from a larger applicant pool.

### 3.4 Evaluation metrics

The primary fairness outcome is the female-to-male selection-rate ratio in the top 20%. A ratio of 1 indicates equal selection rates. The equal-opportunity gap compares true-positive rates among qualified women and qualified men. Ranking quality is measured with AUC against the binary qualified indicator, NDCG@500 with binary qualified relevance, and precision in the selected group. AUC is the probability that a randomly drawn qualified candidate receives a higher model score than a randomly drawn unqualified candidate, with tied scores handled through average ranks. Continuous latent qualification defines the qualified indicator through the 72nd percentile threshold and is not itself the AUC outcome. Secondary measures include false-positive-rate gaps, qualification rates across predicted historical-shortlisting score deciles, intersectional selection rates and counterfactual score change.

Bootstrap confidence intervals use 500 resamples of the held-out set. Robustness checks repeat the simulation across ten seeds, vary historical-bias scale and proxy strength, evaluate thresholds from 5% to 50%, and ablate individual proxy features.

### 3.5 Counterfactual audit

For female candidates in the held-out set, three interventions are evaluated separately in the naive model. Gender is flipped while career-gap status stays fixed. Career-gap status is set to zero while gender stays fixed. Both changes are then applied together. Other observed features remain fixed in each intervention. Mean score changes measure direct model sensitivity to each input and to their combination under the simulation design. This is a model audit, not an estimate of how a real employer would respond to a changed application.

## 4. Results

### 4.1 Historical labels reproduce disparity

The naive historical model selects 13.6% of female candidates and 26.9% of male candidates in the top 20%. The female-to-male selection-rate ratio is 0.506, with a bootstrap 95% interval from 0.442 to 0.580. Among qualified candidates, the true-positive rate is 0.430 for women and 0.696 for men, producing an equal-opportunity gap of -0.267. AUC against the binary qualified indicator is 0.886 and precision in the selected group is 0.745.

The counterfactual audit separates direct gender sensitivity from career-gap sensitivity. For female candidates in the naive model, flipping gender alone raises mean score by 0.088 probability points. Removing career gap alone raises mean score by 0.022 probability points. The combined intervention raises mean score by 0.113 probability points, holding other observed features fixed. The combined effect is close to the sum of the separate effects, with a small interaction through the logistic score function.

### Table 1. Main held-out results at the top-20% threshold

| Model | Female selection | Male selection | Ratio | 95% CI | Equal-opportunity gap | AUC | NDCG@500 | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive historical | 0.136 | 0.269 | 0.506 | 0.442 to 0.580 | -0.267 | 0.886 | 0.874 | 0.745 |
| Blind | 0.188 | 0.213 | 0.883 | 0.773 to 1.010 | -0.054 | 0.892 | 0.885 | 0.755 |
| Proxy-reduced | 0.199 | 0.201 | 0.991 | 0.865 to 1.127 | 0.002 | 0.928 | 0.937 | 0.840 |
| Reweighted direct-proxy-reduced | 0.199 | 0.201 | 0.991 | 0.866 to 1.123 | 0.004 | 0.928 | 0.939 | 0.836 |

Notes - Held-out n = 4,000. AUC uses the binary qualified indicator. Bootstrap intervals use 500 resamples with the selected set fixed at the original top-20% cutoff.

### Table 2. Counterfactual audit, female candidates, naive model

| Intervention | Mean score change |
|---|---:|
| Gender flipped only | 0.088 |
| Career gap removed only | 0.022 |
| Combined intervention | 0.113 |

### 4.2 Gender-blind design leaves proxy pathways

Removing gender from the feature set raises the selection-rate ratio to 0.883 and reduces the equal-opportunity gap to -0.054. AUC rises slightly to 0.892. The remaining disparity is consistent with proxy pathways through career gap, socioeconomic status, language background and university prestige.

Feature ablation clarifies the mechanism. Removing gender alone produces the largest single-feature improvement. Removing one proxy at a time while retaining gender leaves the ratio close to 0.48 to 0.50. Removing gender and all modelled proxies raises the ratio to 0.991. Fairness through unawareness is therefore incomplete in this design because the historical label and correlated features continue to transmit group-linked information.

### 4.3 Direct-proxy reduction and reweighting

The direct-proxy-reduced model reaches a selection-rate ratio of 0.991, an equal-opportunity gap of 0.002, AUC of 0.928 against the binary qualified indicator and selected-group precision of 0.840. The reweighted direct-proxy-reduced model reaches the same selection-rate ratio, an equal-opportunity gap of 0.004, AUC of 0.928 and precision of 0.836.

Reweighting contributes little incremental change beyond direct-proxy reduction in the main specification. Selection ratio stays at 0.991, AUC stays at 0.928, equal-opportunity gap moves from 0.002 to 0.004, NDCG@500 moves from 0.937 to 0.939 and precision moves from 0.840 to 0.836. Across ten seeds, mean selection ratio moves from 0.983 for direct-proxy reduction to 0.985 with reweighting. Feature-set change drives most observed improvement under these simulation assumptions, while reweighting provides a comparatively small additional adjustment. Residual group information in skills, education and English proficiency also means direct-proxy reduction leaves embedded proxy pathways in place.

Ranking quality improves alongside fairness in this simulation because historical bias acts as noise relative to latent qualification. That result should not be generalised into a claim that fairness interventions always improve accuracy. In real hiring, qualification is multidimensional, labels may contain valid private information, and feature removal can discard job-relevant signals. The simulation shows a possible alignment under a specific data-generating process and identifies the empirical quantities that require field measurement.

### 4.4 Robustness

Across ten seeds, mean selection-rate ratios are 0.442 for the naive model, 0.823 for the blind model, 0.983 for the direct-proxy-reduced model and 0.985 for the reweighted direct-proxy-reduced model. Mean AUC values are 0.873, 0.882, 0.922 and 0.922 respectively. The ordering of models is stable across seeds.

Sensitivity analysis varies historical-bias scale and proxy strength. Disparities grow as historical bias strengthens. The blind model remains exposed when proxy strength is high. Threshold analysis shows that selective ranking cutoffs can amplify group differences, making the interview-capacity constraint part of the fairness problem rather than a neutral operational choice.

Intersectional results show the combined burden of gender, socioeconomic status and language background. Aggregate gender parity can hide subgroup disadvantage, so employer audits should report intersectional selection rates with privacy-preserving cell-size rules.

### Table 3. Selection-rate ratio across ranking thresholds

| Model | Top 5% | Top 10% | Top 20% | Top 30% | Top 50% |
|---|---:|---:|---:|---:|---:|
| Naive historical | 0.275 | 0.413 | 0.506 | 0.578 | 0.675 |
| Blind | 0.708 | 0.857 | 0.883 | 0.901 | 0.907 |
| Proxy-reduced | 1.037 | 1.026 | 0.991 | 1.006 | 1.018 |
| Reweighted direct-proxy-reduced | 1.037 | 1.026 | 0.991 | 1.013 | 1.022 |

### Table 4. Sensitivity of the reweighted model selection-rate ratio

Rows vary historical-bias scale. Columns vary proxy strength.

| Bias scale | Proxy 0.0 | Proxy 0.5 | Proxy 1.0 | Proxy 1.5 |
|---|---:|---:|---:|---:|
| 0.0 | 1.016 | 1.011 | 1.001 | 0.991 |
| 0.5 | 1.006 | 1.001 | 0.981 | 0.952 |
| 1.0 | 0.986 | 1.016 | 0.991 | 0.957 |
| 1.5 | 1.001 | 0.981 | 0.962 | 0.952 |

### Table 5. Feature ablation

| Variant | Selection ratio | AUC | Equal-opportunity gap |
|---|---:|---:|---:|
| All features | 0.506 | 0.886 | -0.267 |
| Remove female | 0.883 | 0.892 | -0.054 |
| Remove career gap | 0.482 | 0.892 | -0.277 |
| Remove low SES | 0.484 | 0.892 | -0.283 |
| Remove Kyrgyz-dominant | 0.501 | 0.892 | -0.281 |
| Remove prestige university | 0.484 | 0.890 | -0.286 |
| Remove all proxies | 0.991 | 0.928 | 0.002 |

### Table 6. Intersectional selection rates at the top-20% threshold

| Group | n | Naive | Reweighted | Qualified rate |
|---|---:|---:|---:|---:|
| Male, higher SES, Russian/English-dominant | 702 | 0.416 | 0.242 | 0.301 |
| Male, higher SES, Kyrgyz-dominant | 413 | 0.278 | 0.235 | 0.308 |
| Male, low SES, Russian/English-dominant | 425 | 0.191 | 0.167 | 0.247 |
| Male, low SES, Kyrgyz-dominant | 376 | 0.074 | 0.125 | 0.189 |
| Female, higher SES, Russian/English-dominant | 718 | 0.245 | 0.244 | 0.312 |
| Female, higher SES, Kyrgyz-dominant | 404 | 0.136 | 0.223 | 0.280 |
| Female, low SES, Russian/English-dominant | 490 | 0.086 | 0.159 | 0.241 |
| Female, low SES, Kyrgyz-dominant | 472 | 0.023 | 0.153 | 0.210 |

### Table 7. Ten-seed robustness, mean and standard deviation

| Model | Selection ratio | AUC | Equal-opportunity gap |
|---|---:|---:|---:|
| Naive historical | 0.442 (0.044) | 0.873 (0.007) | -0.313 (0.039) |
| Blind | 0.823 (0.057) | 0.882 (0.005) | -0.080 (0.034) |
| Proxy-reduced | 0.983 (0.041) | 0.922 (0.003) | 0.002 (0.028) |
| Reweighted direct-proxy-reduced | 0.985 (0.043) | 0.922 (0.003) | 0.002 (0.031) |

### Table 8. Training-only qualification threshold sensitivity

The training-only specification defines the 72nd-percentile latent-quality threshold from training candidates and applies it unchanged to held-out candidates. Test qualified prevalence moves from 0.267 to 0.259. Selection ratios remain unchanged because model scores and ranking thresholds stay fixed. Equal-opportunity gaps and AUC move only slightly, and model ordering stays intact.

| Model | Full-sample AUC | Training-only AUC | Full-sample EO gap | Training-only EO gap | Selection ratio |
|---|---:|---:|---:|---:|---:|
| Naive historical | 0.886 | 0.887 | -0.267 | -0.266 | 0.506 |
| Blind | 0.892 | 0.892 | -0.054 | -0.050 | 0.883 |
| Direct-proxy-reduced | 0.928 | 0.929 | 0.002 | 0.002 | 0.991 |
| Reweighted direct-proxy-reduced | 0.928 | 0.929 | 0.004 | 0.004 | 0.991 |

## 5. Discussion

The findings support a stage-specific audit model for AI-assisted recruitment. Employers and platforms should document the source and meaning of training labels, test whether historical decisions encode group penalties, map proxy pathways, evaluate ranking thresholds, monitor intersectional outcomes and provide human review and candidate contestation. Consultation with affected jobseekers and worker representatives belongs inside that audit process, particularly where formal social dialogue on AI remains underdeveloped.

For Kyrgyzstan, the immediate empirical task is baseline measurement. Researchers need to establish which employers and platforms use AI assistance, at which recruitment stages, with what disclosure to candidates, and with what stage-by-stage outcomes. Candidate surveys and interviews can measure experience, opacity and perceived fairness. Employer and platform records, collected with consent and privacy protection, are required for outcome disparities. Public job-advertisement data can map AI disclosure, language requirements and gendered wording before field access is secured.

The simulation also clarifies what a responsible mitigation claim requires. Removing gender is a design choice, not an audit result. Direct-proxy reduction requires a defensible account of job relevance. Reweighting requires a normative target and legal review. Human override requires monitoring because reviewers can reproduce the same historical pattern the model learned. Each intervention needs outcome evaluation after deployment.

## 6. Limitations

All candidates and outcomes are synthetic. Historical bias parameters, group prevalences and qualification weights are assumptions chosen to study mechanisms. Latent qualification is known in the simulation and unobserved in real hiring. Gender is modelled as binary for tractability, while field research should use respectful self-identification and privacy-preserving reporting. Logistic regression is intentionally interpretable and may understate nonlinear proxy reconstruction by more flexible models. The study does not estimate discrimination in Kyrgyzstan, evaluate any real employer or platform, or establish legal compliance for any mitigation.

## 7. Conclusion

When a candidate-ranking model learns from historical shortlisting, the label can carry the bias. Gender-blind feature removal reduces direct disparity while leaving proxy pathways through career gaps, socioeconomic status, language background and university prestige. Direct-proxy reduction and reweighting move selection close to parity in this simulation and improve ranking quality against the known qualification benchmark. The next step is empirical - consented Kyrgyz field data, employer and platform stage outcomes, public job-ad evidence and consultation with affected jobseekers. That evidence can turn an audit architecture into a measurable account of how AI-assisted recruitment shapes early-career opportunity.

## Appendix A. Data-generating process and estimation specification

### A.1 Candidate attributes

The simulation draws n = 12,000 candidates with NumPy default_rng and seed 20261216. Binary attributes are generated sequentially.

- Female - Bernoulli(0.52).
- Low socioeconomic status - Bernoulli(0.42 + 0.05 x female).
- Kyrgyz-dominant language background - Bernoulli(0.38 + 0.10 x low SES).
- Career gap - Bernoulli(0.07 + 0.20 x female + 0.04 x low SES).
- Prestige university - Bernoulli(0.38 - 0.18 x low SES).

Continuous attributes are generated as follows, with proxy strength s = 1 in the main specification.

- Skills score - Normal(0, 1) - 0.12 x s x low SES.
- Experience years - Normal(2.2, 1.4), clipped to [0, 8].
- Education years - Normal(15.2, 1.5) - 0.5 x low SES, clipped to [11, 20].
- English score - Normal(62, 16) - 10 x s x Kyrgyz-dominant - 6 x s x low SES, clipped to [0, 100].
- Job relevance - Normal(0, 1).

### A.2 Latent qualification and qualified indicator

Latent qualification Q equals 0.85 x skills + 0.22 x experience + 0.16 x (education - 15) + 0.012 x (English - 60) + 0.55 x job relevance + Normal(0, 0.65). The binary qualified indicator equals one when Q exceeds the 72nd percentile of Q in the full simulated sample. The threshold is computed before the train-test split, so qualified prevalence is fixed at 28% by construction. This is an evaluation benchmark inside the simulation.

### A.3 Historical shortlisting label

The historical shortlisting probability is sigmoid(-0.55 + 0.95 x Q + b x [-0.55 x female - 0.65 x career gap - 0.38 x low SES - 0.42 x Kyrgyz-dominant + 0.48 x prestige university] + Normal(0, label noise)), where b is historical-bias scale and equals one in the main specification. Label noise equals zero in the main specification. The historical label is a Bernoulli draw from that probability.

### A.4 Split, models and optimisation

Candidates are permuted with NumPy default_rng seed 99. The first 8,000 form the training set and the remaining 4,000 form the held-out test set. Each model is logistic regression implemented with full-batch gradient descent, learning rate 0.08, 900 epochs, feature standardisation using training means and standard deviations, intercept included, and L2 penalty 0.01 on non-intercept weights divided by training sample size in the gradient. Sample weights are normalised to mean one before fitting.

### A.5 Selection, metrics and uncertainty

Selection at threshold share p uses scores at or above the (1 - p) quantile of held-out scores. The main threshold is p = 0.20. Selection-rate ratio divides the female selection rate by the male selection rate. Equal-opportunity gap subtracts the male true-positive rate from the female true-positive rate among candidates with qualified indicator equal to one. AUC uses the binary qualified indicator with average ranks for ties. NDCG@500 uses binary qualified relevance. Precision divides qualified selected candidates by all selected candidates. Bootstrap intervals resample held-out candidates 500 times with seed 7 and hold the original selected set and cutoff fixed, so intervals capture sampling variation in group selection rates conditional on model scores and cutoff.

### A.6 Robustness designs

Seed robustness repeats data generation and splitting for seeds 20261216 through 20261225. Sensitivity analysis crosses historical-bias scale b in {0, 0.5, 1.0, 1.5} with proxy strength s in {0, 0.5, 1.0, 1.5}. Proxy strength scales the low-SES shift in skills and the language and low-SES shifts in English score. Threshold robustness evaluates top shares {5%, 10%, 20%, 30%, 50%}. Feature ablation removes one naive-model feature at a time and then removes all modelled proxies. Qualification-by-score-decile tables group held-out predicted historical-shortlisting scores into deciles and report mean score, qualified rate and female share. The model predicts historical shortlisting, so this analysis describes association with simulated qualification and carries no conventional probability-calibration claim against qualification.

## Ethics statement

This simulation uses synthetic data only. No human participants, personal data or employer records were used. Future field research requires informed consent, ethics review through the appropriate institutional route, secure data storage, anonymisation and candidate contestation safeguards.

## Data and code availability

Synthetic data generation, model training, evaluation, robustness checks, figures and reports are reproducible from the project repository. The fixed seed is 20261216.

## Author contribution and AI-use disclosure

[To be completed truthfully by the author before submission, following the target venue policy. The author must review, understand and take responsibility for all code, analysis, claims and references.]

## References

Barocas, Solon, and Andrew D. Selbst. 2016. Big Data's Disparate Impact.
California Law Review 104 (3) - 671-732. https://doi.org/10.15779/Z38BG31

Bogen, Miranda, and Aaron Rieke. 2018. Help Wanted - An Examination of Hiring
Algorithms, Equity, and Bias. Upturn. https://www.upturn.org/work/help-wanted/

Chen, Le, Ruijun Ma, Anikó Hannák, and Christo Wilson. 2018. Investigating the
Impact of Gender on Rank in Resume Search Engines. Proceedings of the 2018 CHI
Conference on Human Factors in Computing Systems.
https://doi.org/10.1145/3173574.3174225

Chouldechova, Alexandra. 2017. Fair Prediction with Disparate Impact - A Study of
Bias in Recidivism Prediction Instruments. Big Data 5 (2) - 153-163.
https://doi.org/10.1089/big.2016.0047

Doellgast, Virginia, Shruti Appalla, Dina Ginzburg, Jeonghun Kim, and Wen Li
Thian. 2025. Global Case Studies of Social Dialogue on AI and Algorithmic
Management. ILO Working Paper 144. International Labour Organization.
https://doi.org/10.54394/VOQE4924

Dwork, Cynthia, Moritz Hardt, Toniann Pitassi, Omer Reingold, and Richard Zemel.
2012. Fairness Through Awareness. Proceedings of the 3rd Innovations in
Theoretical Computer Science Conference - 214-226.
https://doi.org/10.1145/2090236.2090255

Elass, Kenza, Germain Gauthier, Debora Nozza, and Paola Profeta. 2026. Automating
Inequality? Gender Bias in AI-Mediated Labor Markets. Proceedings of the National
Academy of Sciences 123 (47) - e2534118123.
https://doi.org/10.1073/pnas.2534118123

European Parliament and Council of the European Union. 2024. Regulation (EU)
2024/1689 Laying Down Harmonised Rules on Artificial Intelligence. Consolidated
version of 27 July 2026, amended by Regulation (EU) 2026/1744. EUR-Lex.
https://eur-lex.europa.eu/eli/reg/2024/1689/2026-07-27/eng/pdf

Gomez Tamayo, Sofia, and Andrea Petrelli. 2025. Work Transformed - The Promise
and Peril of Artificial Intelligence. ILO Brief. International Labour
Organization. https://doi.org/10.54394/PJST2835

Hardt, Moritz, Eric Price, and Nathan Srebro. 2016. Equality of Opportunity in
Supervised Learning. Advances in Neural Information Processing Systems 29 -
3315-3323.
https://proceedings.neurips.cc/paper_files/paper/2016/hash/6a9659feb1216f14f7384ba499518b38-Abstract.html

Kamiran, Faisal, and Toon Calders. 2012. Data Preprocessing Techniques for
Classification Without Discrimination. Knowledge and Information Systems 33 -
1-33. https://doi.org/10.1007/s10115-011-0463-8

Kleinberg, Jon, Sendhil Mullainathan, and Manish Raghavan. 2017. Inherent
Trade-Offs in the Fair Determination of Risk Scores. Leibniz International
Proceedings in Informatics 67 - 43-1 to 43-23.
https://doi.org/10.4230/LIPIcs.ITCS.2017.43

Lambrecht, Anja, and Catherine Tucker. 2019. Algorithmic Bias? An Empirical Study
of Apparent Gender-Based Discrimination in the Display of STEM Career Ads.
Management Science 65 (7) - 2966-2981. https://doi.org/10.1287/mnsc.2018.3093

Mehrabi, Ninareh, Fred Morstatter, Nripsuta Saxena, Kristina Lerman, and Aram
Galstyan. 2021. A Survey on Bias and Fairness in Machine Learning. ACM Computing
Surveys 54 (6) - 1-35. https://doi.org/10.1145/3457607

Raghavan, Manish, Solon Barocas, Jon Kleinberg, and Karen Levy. 2020. Mitigating
Bias in Algorithmic Hiring - Evaluating Claims and Practices. Proceedings of the
2020 Conference on Fairness, Accountability, and Transparency - 469-481.
https://doi.org/10.1145/3351095.3372828

Selbst, Andrew D., danah boyd, Sorelle A. Friedler, Suresh Venkatasubramanian, and
Janet Vertesi. 2019. Fairness and Abstraction in Sociotechnical Systems.
Proceedings of the Conference on Fairness, Accountability, and Transparency -
59-68. https://doi.org/10.1145/3287560.3287598

Sormani, Roberto Claudio, Sarah Shaukat, and Pablo Villalobos Dintrans. 2025. World Bank. Addressing the Gender Gap in Labor Force Participation in Central Asia -
Insights from a Survey of 6,000 Working-Age Adults.
https://documents1.worldbank.org/curated/en/099021325131515118/txt/P178326-6a0382e2-2749-4a6c-b47e-ad955860f416.txt

Suresh, Harini, and John V. Guttag. 2021. A Framework for Understanding Sources
of Harm Throughout the Machine Learning Life Cycle. Proceedings of EAAMO 2021 -
Equity and Access in Algorithms, Mechanisms, and Optimization.
https://doi.org/10.1145/3465416.3483305
