# Literature Review - Bias in AI-Assisted Candidate Ranking

Prepared 16 December 2026 for the candidate-ranking bias audit manuscript.
Companion bibliography - `../references.bib` in the project root.

## Scope and verification note

This review covers 18 primary academic and official sources on bias in
AI-assisted candidate ranking, gender disparities, proxy variables, historical
labels, fairness metrics, mitigation, algorithmic hiring audits, the EU AI Act,
ILO social dialogue, and Central Asia labour-market context. Every citation was
checked against a publisher, proceedings, journal, or official institutional
record for authors, year, title, venue, and DOI or official URL. Recent 2026
material and the amended EU AI Act timetable were checked against the primary
PNAS record and the EUR-Lex consolidated text. The World Bank document identifier dates the document to 13 February 2025.

The central question for the manuscript is narrow and empirical. How do
AI-assisted recruitment and candidate-matching systems affect gender disparities
in early-career employment opportunities in Kyrgyzstan? The simulation can
identify mechanisms under stated assumptions. The future Kyrgyz field study must
establish prevalence, stage-specific outcomes, candidate experience, employer
practice, and governance routes with consent-based data.

## 1. How bias enters candidate ranking

Barocas and Selbst (2016) provide the foundational account of disparate impact
in data mining. Their argument is that algorithms inherit prejudices from prior
decision makers, reflect wider social bias, and discover regularities that encode
pre-existing exclusion. For hiring, the key mechanisms are target-variable
definition, historical labels, feature selection, proxies for protected
attributes, and masking. A model trained to predict past shortlisting learns the
decision rule that produced those labels, including any gendered component.
Removing gender from the feature set leaves correlated routes open through
career gaps, university prestige, language signals, extracurricular patterns,
and socioeconomic markers.

Suresh and Guttag (2021) widen that account across the machine learning life
cycle. Their seven sources of harm span historical bias, representation bias,
measurement bias, aggregation bias, learning bias, evaluation bias, and
deployment bias. This framework is directly useful for the manuscript causal
diagram because it separates the world that generated the labels from sampling,
feature and label measurement, model choice, benchmark choice, and use in a live
recruitment funnel. A ranking model can therefore perform well on a historical
benchmark while reproducing unequal access at deployment.

Mehrabi et al. (2021) survey bias sources and fairness definitions across machine
learning. Their taxonomy supports the manuscript structure because it connects
data bias, algorithmic bias, and user or deployment interaction with group and
individual fairness criteria. The survey is secondary evidence, so the manuscript
should cite it for orientation and cite primary papers for formal claims.

Raghavan, Barocas, Kleinberg, and Levy (2020) move the discussion into vendor
practice. They reviewed algorithmic pre-employment assessment vendors and found
that public claims about bias mitigation often leave prediction targets, training
data, validation populations, and fairness criteria underspecified. This matters
for Kyrgyzstan because imported tools may arrive with validation evidence from
other labour markets and languages. Local audit questions should ask what outcome
the tool predicts, whose past decisions supplied the labels, which groups were
represented in validation, which fairness metric was optimised, and how errors
vary by gender, language, region, and socioeconomic background.

Bogen and Rieke (2018) map predictive tools across sourcing, screening,
interviewing, and selection. Their stage-based framing prevents a common design
error in hiring research, namely studying only the final ranking score while
missing earlier exclusion through targeted advertisements, keyword filters,
assessment design, and recruiter search behaviour. The Kyrgyz field study should
therefore record the full funnel wherever consent and records allow.

## 2. Gender evidence from audits and field settings

Chen, Ma, Hannak, and Wilson (2018) audited resume search engines on Indeed,
Monster, and CareerBuilder using 35 job titles in 20 United States cities and
data on about 855,000 candidates. They distinguished individual unfairness,
where similar candidates receive different ranks, from group unfairness, where
rank distributions differ by group. Controlled experiments indicated that the
sites did not use inferred gender as an explicit ranking feature. The lesson for
the manuscript is precise. Explicit gender use and gendered rank outcomes are
separate empirical questions, and both need measurement.

Lambrecht and Tucker (2019) show how a gender-neutral delivery objective can
produce unequal exposure before application. In their STEM career advertisement
field test, the advertisement was shown to more than 20% more men than women
because younger women were a more expensive demographic to reach and the delivery
system optimised cost-effectiveness. For candidate ranking research, exposure is
part of access. A fair shortlist among applicants can coexist with unequal
opportunity to see the vacancy.

Elass, Gauthier, Nozza, and Profeta (2026) provide the strongest recent audit
evidence on generative AI in labour markets. In randomised audit experiments,
large language models generated gender-stereotypical CVs and produced screening
scores and wage recommendations that tracked occupational gender segregation and
wage gaps. Screening penalised women in male-dominated occupations and favoured
women in female-dominated occupations. Their distinction between generation bias
and evaluation bias is important for Kyrgyzstan because candidates may use AI to
write CVs while employers use related systems to screen them, creating a double
filter. Average parity can also hide occupation-specific penalties, so the field
study should disaggregate by occupation and sector.

Together, these studies support three design choices. First, measure exposure,
application, ranking, shortlisting, interview, and offer as separate stages.
Second, combine group metrics with matched or counterfactual individual tests.
Third, disaggregate by occupation because pooled gender effects can cancel out
across segregated labour markets.

## 3. Fairness metrics and their trade-offs

Dwork, Hardt, Pitassi, Reingold, and Zemel (2012) formalise individual fairness
as similar individuals receiving similar treatment under a task-specific metric.
The counterfactual audit in the simulation follows this logic when gender and
career-gap status are flipped while qualifications stay fixed. The hard part is
defining similarity in a defensible way. Qualifications, experience, language
skills, and job requirements need explicit justification before a counterfactual
comparison can carry a fairness claim.

Hardt, Price, and Srebro (2016) define equalized odds and equality of
opportunity. Equality of opportunity requires equal true-positive rates across
groups among qualified candidates. In ranking terms, qualified women and
qualified men should have similar chances of reaching the shortlist. This metric
fits the simulation because latent qualification is known by construction. In
field data, qualification is contested and usually proxied by later performance,
which introduces selection and measurement problems.

Kleinberg, Mullainathan, and Raghavan (2017) prove that calibration, balance for
the positive class, and balance for the negative class generally cannot hold
simultaneously outside constrained cases. Chouldechova (2017) reaches a related
result for predictive parity and error-rate balance when base rates differ. For
the manuscript, these impossibility results block any claim that one metric
settles fairness. The paper should report a metric bundle, explain the normative
reason for prioritising each metric, and show where conclusions change across
metrics.

A defensible bundle for candidate ranking includes selection-rate ratios,
equal-opportunity gaps among qualified candidates, false-negative rate gaps,
precision at the shortlist size, NDCG or rank-quality measures, calibration by
group where scores claim probability meaning, intersectional selection rates,
and counterfactual score changes for matched profiles. Each metric answers a
different question. Selection rates describe access. Equal opportunity describes
qualified-candidate loss. Precision and NDCG describe ranking utility under the
chosen relevance definition. Counterfactual tests describe sensitivity to
protected or proxy attributes for otherwise similar profiles.

## 4. Mitigation and its limits

Kamiran and Calders (2012) compare suppression, massaging, reweighing, and
resampling as preprocessing methods for discrimination-aware classification.
Reweighing adjusts instance weights so group membership and the historical label
become statistically independent in the weighted training data. The simulation
uses this logic. Its limit is equally important. Reweighing targets label parity
in training data, depends on recorded group membership, and can change error
patterns in ways that need group-specific evaluation. It also treats the
historical label distribution as the object to correct, while the deeper problem
may sit in the label definition itself.

Direct-proxy reduction has a similar boundary. Removing career-gap, prestige, language,
or socioeconomic features can reduce indirect gender signalling, and it can also
remove job-relevant information or shift weight onto remaining correlates. The
manuscript should therefore report feature ablation, proxy predictability of
gender, and performance changes by group. A direct-proxy-reduced model earns a fairness
claim only through measured outcomes across the metric bundle.

Selbst, boyd, Friedler, Venkatasubramanian, and Vertesi (2019) warn against
abstraction traps in fair machine learning. Fairness belongs to the sociotechnical
system around the model, including recruitment institutions, labour law, candidate
recourse, employer incentives, and worker voice. Technical mitigation without
process design can frame the wrong problem, travel poorly to a new context,
formalise a contested value as a metric, create ripple effects, or present a
technical fix for an institutional problem. This source anchors the manuscript
governance section and the ILO social-dialogue framing.

## 5. Governance - EU AI Act and ILO social dialogue

Regulation (EU) 2024/1689 classifies AI systems intended for recruitment or
selection of natural persons as high risk under Annex III, point 4(a). The text
explicitly covers targeted job advertisements, analysing and filtering job
applications, and evaluating candidates. The consolidated text checked on
16 December 2026 includes amendment Regulation (EU) 2026/1744 and states that
Chapter III, Sections 1, 2, and 3 apply from 2 December 2027 for Annex III
high-risk systems. The manuscript can use the EU framework as a governance
comparator for risk management, data governance, documentation, transparency,
human oversight, accuracy, robustness, and post-market monitoring. It should
avoid presenting EU duties as Kyrgyz law.

Doellgast, Appalla, Ginzburg, Kim, and Thian (2025) examine social dialogue on AI
and algorithmic management across national, sectoral, company, and workplace
levels. Their action fields cover employment and skill impacts, algorithmic
management practices, and working conditions in AI value chains. For recruitment,
the transferable lesson is worker and candidate voice in system design, audit
access, explanation, contestation, and remedy. Social dialogue gives the Kyrgyz
study a governance route beyond vendor self-assessment.

Gomez Tamayo and Petrelli (2025) synthesise ILO evidence on AI opportunities and
risks for employment. The brief supports the framing that algorithmic tools in
hiring, performance management, and scheduling need accountability and inclusive
policymaking, especially where consultation is weak. Used together, the ILO
sources connect the technical audit to decent work, equality of opportunity, and
institutional safeguards.

## 6. Central Asia and Kyrgyzstan context

Sormani, Shaukat, and Villalobos Dintrans report a World Bank survey of 6,000
working-age adults in the Kyrgyz Republic, Tajikistan, and Uzbekistan, conducted
by computer-assisted telephone interviews from 2 February to 18 March 2023, with
2,000 respondents per country. In the Kyrgyz survey sample, 61.7% of men were
employed compared with 43.2% of women. The report also notes higher employment
rates in the survey sample than in national surveys, especially for women in the
Kyrgyz Republic and Tajikistan, so the figures should be cited as survey-sample
evidence with that caveat. Care responsibilities, gender norms, sectoral
segregation, hours, earnings, and job flexibility shape women labour-market
participation in the region.

This context matters for AI-assisted recruitment in three ways. First, historical
hiring labels in Kyrgyzstan would be generated inside an already unequal labour
market, so label bias is a credible mechanism to test. Second, proxies such as
career gaps, part-time history, sector, region, language of education, and
university prestige may carry gendered information. Third, early-career women
may face compounding barriers across advertisement exposure, application
confidence, CV generation, screening, and interview access. The field study can
test these mechanisms locally instead of importing effect sizes from the United
States or Europe.

The credible evidence gap is specific. The sources reviewed here establish
mechanisms, metrics, audit designs, and governance models, and they document
gender inequality in Central Asia. They do not establish how widely AI-assisted
recruitment is used in Kyrgyzstan, which tools employers use, which languages the
tools handle well, how candidates experience screening, or whether stage-specific
gender disparities arise in Kyrgyz hiring funnels. That gap is the contribution
space for the simulation plus field study, provided the simulation stays labelled
as mechanism evidence and the field study supplies local prevalence and outcome
evidence.

## 7. Synthesis table

| Source | What it contributes | Gap the simulation plus Kyrgyz field study can address |
|---|---|---|
| Barocas and Selbst (2016) | Target variables, historical labels, feature selection, proxies, and masking as routes to disparate impact | Simulation shows label and proxy mechanisms under controlled assumptions. Field study tests which routes appear in Kyrgyz tools and employer data |
| Suresh and Guttag (2021) | Seven sources of harm across data, modelling, evaluation, and deployment | Causal diagram can map each harm source to a Kyrgyz recruitment stage and a measurable indicator |
| Mehrabi et al. (2021) | Taxonomy of bias sources and fairness definitions | Manuscript can use the taxonomy for structure while grounding formal claims in primary sources |
| Dwork et al. (2012) | Individual fairness and similarity-based treatment | Counterfactual profile tests can be adapted to Kyrgyz CVs with justified similarity criteria |
| Hardt, Price, and Srebro (2016) | Equalized odds and equality of opportunity | Simulation reports qualified-candidate loss. Field study needs a defensible qualification measure and stage outcomes |
| Kleinberg, Mullainathan, and Raghavan (2017) | Impossibility of satisfying calibration and balance conditions together outside constrained cases | Metric bundle can show trade-offs explicitly for ranking thresholds and shortlist sizes |
| Chouldechova (2017) | Predictive parity and error-rate balance conflict when base rates differ | Field analysis can report base-rate differences by occupation before choosing fairness criteria |
| Kamiran and Calders (2012) | Suppression, massaging, reweighing, and resampling as preprocessing mitigation | Simulation compares gender-blind, direct-proxy-reduced, and reweighted models. Field work can test whether employers or vendors use any mitigation |
| Raghavan et al. (2020) | Vendor claims, prediction targets, validation gaps, and legal-technical trade-offs in pre-employment assessment | Kyrgyz employer and vendor interviews can document tool provenance, validation population, language coverage, and audit practice |
| Bogen and Rieke (2018) | Hiring funnel stages from sourcing to selection and bias by default without active mitigation | Field study can measure exposure, application, screening, interview, and offer stages separately |
| Chen et al. (2018) | Resume-search audit separating individual unfairness, group unfairness, and explicit gender use | Kyrgyz audit can test recruiter search, job-board ranking, and matched-profile outcomes where access is lawful and ethical |
| Lambrecht and Tucker (2019) | Cost-optimised advertisement delivery produced unequal gender exposure | Field study can examine targeted vacancy exposure and platform delivery in Kyrgyzstan |
| Elass et al. (2026) | Randomised LLM audit separating CV generation bias from evaluation bias, with occupation-specific screening effects | Kyrgyz-language and Russian-language CV generation plus screening tests can localise the double-filter mechanism |
| Selbst et al. (2019) | Abstraction traps and sociotechnical framing of fairness | Governance design can include candidate recourse, worker voice, employer accountability, and context-specific process measures |
| European Union (2024, consolidated 2026) | Recruitment AI as high risk under Annex III point 4(a), with amended application date of 2 December 2027 for Annex III duties | EU duties can serve as an audit checklist comparator while Kyrgyz legal duties are assessed separately |
| Doellgast et al. (2025) | Social dialogue case studies on AI and algorithmic management | Kyrgyz study can include worker representatives, youth and women organisations, employers, and public institutions in audit design |
| Gomez Tamayo and Petrelli (2025) | ILO synthesis on AI, employment, discrimination risk, and inclusive policymaking | Policy brief can translate audit findings into decent-work safeguards for Kyrgyz recruitment |
| Sormani, Shaukat, and Villalobos Dintrans (2025) | Central Asia survey evidence on gender employment gaps, care, norms, sector, hours, and earnings | Field study can connect AI screening mechanisms to Kyrgyz early-career transitions and care-related career gaps |

## 8. Implications for manuscript design

1. State the estimand clearly. The simulation estimates mechanism strength under
   synthetic assumptions. The field study estimates local prevalence, stage
   disparities, and candidate experience.
2. Publish the causal diagram before fieldwork, with gender, care history,
   socioeconomic background, language, education prestige, historical labels,
   ranking score, shortlist, interview, and offer as separate nodes.
3. Report the metric bundle at several shortlist sizes, with bootstrap intervals
   and intersectional breakdowns by gender, career gap, region, language, and
   socioeconomic proxy where sample size and privacy allow.
4. Run sensitivity analysis across historical-label bias strength, proxy
   correlation, base rates, occupation segregation, and qualification measurement
   error.
5. Add a matched-profile audit for CV generation and screening in Kyrgyz, Russian,
   and English where tools and consent routes allow.
6. Interview employers and vendors on prediction target, training data, validation
   population, language performance, fairness testing, human override, candidate
   notice, explanation, and appeal.
7. Co-design candidate instruments with young women, and include worker or youth
   representatives in interpretation through a social-dialogue lens.
8. Pre-register hypotheses, metrics, thresholds, exclusions, and subgroup analyses
   before outcome data are examined.

## 9. Claims to avoid

- Avoid claiming the synthetic simulation estimates discrimination in Kyrgyzstan
  or evaluates any real employer or platform.
- Avoid presenting simulation bias parameters as empirical estimates.
- Avoid claiming gender removal, direct-proxy reduction, or reweighting makes a real
  hiring system fair or legally compliant.
- Avoid treating one fairness metric as decisive after the impossibility results.
- Avoid claiming Girls in Lead participation gives access to jobseekers or
  recruitment outcomes before consent, sampling, and records routes are established.
- Avoid citing World Bank survey employment rates as national population rates
  without the survey-sample caveat.
- Avoid presenting EU AI Act duties as Kyrgyz law, and recheck the consolidated
  timetable before submission because amendment Regulation (EU) 2026/1744 changed
  application dates.
- Avoid generalising United States resume-search or advertisement-delivery effect
  sizes to Kyrgyzstan.
- Avoid averaging away occupation-specific gender effects, following the PNAS
  audit evidence.
- Avoid claiming a World Bank, ILO, vendor, or employer partnership before a named
  team agrees to a defined collaboration.
- Avoid simultaneous submission to venues whose rules require exclusivity.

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
