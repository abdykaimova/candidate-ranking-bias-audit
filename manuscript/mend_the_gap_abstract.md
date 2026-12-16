# Mend the Gap Workshop - Extended Abstract Draft

## When the Label Is the Bias - Historical Decisions, Proxy Pathways and Gender Disparities in AI-Assisted Candidate Ranking

Aizirek Abdykaimova, American University of Central Asia

AI-assisted recruitment systems can screen, match and rank candidates before a human decision-maker sees an application. This paper asks how historical hiring labels, proxy variables and model-design choices can produce gender disparities in candidate ranking, and which mitigation strategies reduce those disparities while preserving ranking quality. The study is motivated by early-career employment in Kyrgyzstan, where public evidence on AI recruitment prevalence, employer practices and candidate outcomes remains scarce.

I build a reproducible simulation of 12,000 synthetic early-career candidates. Latent qualification depends on skills, experience, education, English proficiency and job relevance. Historical shortlisting reflects latent qualification plus penalties associated with female gender, career gaps, low socioeconomic status and Kyrgyz-dominant language background, plus a premium for university prestige. Four logistic-regression ranking models are trained on historical decisions and evaluated on held-out candidates at a top-20% interview-selection threshold.

A naive model using gender and proxy variables selects women at 0.506 times the male rate. Removing gender alone raises the ratio to 0.883, leaving a measurable proxy pathway. A direct-proxy-reduced and reweighted model reaches 0.991, with AUC against the binary qualified indicator derived from the 72nd-percentile latent-quality threshold rising from 0.886 to 0.928 and the equal-opportunity gap moving from -0.267 to 0.004. Results are robust across ten seeds, bias and proxy-strength grids, ranking thresholds and feature ablations. A counterfactual audit shows that flipping female candidates to male and removing career gap raises their mean naive-model score by 0.113 probability points.

The contribution is an audit architecture and a set of testable hypotheses for empirical research in a small labour market. Simulation results do not estimate discrimination in Kyrgyzstan. The next stage combines consented candidate and employer fieldwork, public job-advertisement data and stage-specific outcome measurement to test whether the simulated mechanisms appear in real recruitment systems.
