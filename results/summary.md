# Results summary

Every number below comes from this run of `make research` (seed 42, dataset SHA-256 `8bf313535b947c9723cbadd5b555aa924d0e3d0962000cecfe0d0378e4388ac0`). Value and 95% CI are read from the files named in the last two columns; CIs are percentile bootstrap intervals over 1,000 resamples of the evaluated projects.

**Sampling note:** ablation variant (e) was run only on a fixed random sample of 300 flagged test projects (seed 42) and is reported only against the full method on that same sample.


## Setup

| Metric | Value | 95% CI | Source | CI source |
|---|---|---|---|---|
| Flagged test projects | 1300 | — | `advice_audit.json:n_flagged_test_projects` | — |
| Test projects | 2000 | — | `advice_audit.json:n_test` | — |
| Decision threshold | 0.3050 | — | `decision.json:default_threshold.threshold` | — |
| Cost ratio (missed delay : false alarm) | 2.0000 | — | `decision.json:default_cost_ratio` | — |
| Selected model (CV) | gb | — | `cv_benchmark.json:selected_model` | — |

## Model (test split)

| Metric | Value | 95% CI | Source | CI source |
|---|---|---|---|---|
| Test auc | 0.8218 | [0.8038, 0.8392] | `production_model.json:test.auc` | `confidence_intervals.json:test_split\|production\|auc` |
| Test pr_auc | 0.8161 | [0.7936, 0.8367] | `production_model.json:test.pr_auc` | `confidence_intervals.json:test_split\|production\|pr_auc` |
| Test brier | 0.1710 | [0.1626, 0.1798] | `production_model.json:test.brier` | `confidence_intervals.json:test_split\|production\|brier` |
| Test ece | 0.0239 | [0.0205, 0.0480] | `production_model.json:test.ece` | `confidence_intervals.json:test_split\|production\|ece` |

## Conformal (alpha 0.10)

| Metric | Value | 95% CI | Source | CI source |
|---|---|---|---|---|
| Coverage | 0.9010 | [0.8870, 0.9140] | `conformal.json:main.coverage` | `confidence_intervals.json:conformal\|0.10\|coverage` |
| Coverage, delayed projects | 0.8807 | [0.8586, 0.9011] | `conformal.json:main.coverage_delayed` | `confidence_intervals.json:conformal\|0.10\|coverage_delayed` |
| Mean set size | 1.3870 | [1.3660, 1.4070] | `conformal.json:main.mean_set_size` | `confidence_intervals.json:conformal\|0.10\|mean_set_size` |
| Share labelled uncertain | 0.3870 | [0.3660, 0.4070] | `conformal.json:main.share_uncertain_both` | `confidence_intervals.json:conformal\|0.10\|share_uncertain` |

## Class-conditional (Mondrian) conformal vs standard (alpha 0.10)

| Metric | Value | 95% CI | Source | CI source |
|---|---|---|---|---|
| standard: coverage | 0.9010 | [0.8870, 0.9140] | `conformal_mondrian.json:by_alpha\|0.10\|standard\|coverage\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|standard\|coverage` |
| standard: coverage_delayed | 0.8807 | [0.8586, 0.9011] | `conformal_mondrian.json:by_alpha\|0.10\|standard\|coverage_delayed\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|standard\|coverage_delayed` |
| standard: coverage_not_delayed | 0.9193 | [0.9017, 0.9344] | `conformal_mondrian.json:by_alpha\|0.10\|standard\|coverage_not_delayed\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|standard\|coverage_not_delayed` |
| standard: share_labelled_uncertain | 0.3870 | [0.3660, 0.4070] | `conformal_mondrian.json:by_alpha\|0.10\|standard\|share_labelled_uncertain\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|standard\|share_labelled_uncertain` |
| standard: share_uncertain_both | 0.3870 | [0.3660, 0.4070] | `conformal_mondrian.json:by_alpha\|0.10\|standard\|share_uncertain_both\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|standard\|share_uncertain_both` |
| standard: share_empty | 0.0000 | [0.0000, 0.0000] | `conformal_mondrian.json:by_alpha\|0.10\|standard\|share_empty\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|standard\|share_empty` |
| standard: mean_set_size | 1.3870 | [1.3660, 1.4070] | `conformal_mondrian.json:by_alpha\|0.10\|standard\|mean_set_size\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|standard\|mean_set_size` |
| mondrian: coverage | 0.9020 | [0.8880, 0.9145] | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|coverage\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|coverage` |
| mondrian: coverage_delayed | 0.9092 | [0.8901, 0.9261] | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|coverage_delayed\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|coverage_delayed` |
| mondrian: coverage_not_delayed | 0.8955 | [0.8773, 0.9122] | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|coverage_not_delayed\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|coverage_not_delayed` |
| mondrian: share_labelled_uncertain | 0.4010 | [0.3780, 0.4220] | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|share_labelled_uncertain\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|share_labelled_uncertain` |
| mondrian: share_uncertain_both | 0.4010 | [0.3780, 0.4220] | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|share_uncertain_both\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|share_uncertain_both` |
| mondrian: share_empty | 0.0000 | [0.0000, 0.0000] | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|share_empty\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|share_empty` |
| mondrian: mean_set_size | 1.4010 | [1.3780, 1.4220] | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|mean_set_size\|estimate` | `conformal_mondrian.json:by_alpha\|0.10\|mondrian\|mean_set_size` |

## Advice audit (flagged test projects)

| Metric | Value | 95% CI | Source | CI source |
|---|---|---|---|---|
| ours: validity | 1.0000 | [1.0000, 1.0000] | `advice_audit_summary.csv:method=ours,validity` | `confidence_intervals.json:advice\|methods\|ours\|validity` |
| ours: median_effort | 0.7843 | [0.7145, 0.8943] | `advice_audit_summary.csv:method=ours,median_effort` | `confidence_intervals.json:advice\|methods\|ours\|median_effort` |
| ours: robustness | 0.5134 | [0.5011, 0.5247] | `advice_audit_summary.csv:method=ours,robustness` | `confidence_intervals.json:advice\|methods\|ours\|robustness` |
| ours_margin_0.05: validity | 1.0000 | [1.0000, 1.0000] | `advice_audit_summary.csv:method=ours_margin_0.05,validity` | `confidence_intervals.json:advice\|methods\|ours_margin_0.05\|validity` |
| ours_margin_0.05: median_effort | 1.0150 | [0.9341, 1.0943] | `advice_audit_summary.csv:method=ours_margin_0.05,median_effort` | `confidence_intervals.json:advice\|methods\|ours_margin_0.05\|median_effort` |
| ours_margin_0.05: robustness | 0.7156 | [0.7036, 0.7261] | `advice_audit_summary.csv:method=ours_margin_0.05,robustness` | `confidence_intervals.json:advice\|methods\|ours_margin_0.05\|robustness` |
| rule_minimum: validity | 0.1492 | [0.1300, 0.1677] | `advice_audit_summary.csv:method=rule_minimum,validity` | `confidence_intervals.json:advice\|methods\|rule_minimum\|validity` |
| rule_minimum: median_effort | 2.2120 | [2.0723, 2.3300] | `advice_audit_summary.csv:method=rule_minimum,median_effort` | `confidence_intervals.json:advice\|methods\|rule_minimum\|median_effort` |
| rule_minimum: robustness | 0.2235 | [0.2060, 0.2410] | `advice_audit_summary.csv:method=rule_minimum,robustness` | `confidence_intervals.json:advice\|methods\|rule_minimum\|robustness` |
| rule_full: validity | 0.7654 | [0.7415, 0.7885] | `advice_audit_summary.csv:method=rule_full,validity` | `confidence_intervals.json:advice\|methods\|rule_full\|validity` |
| rule_full: median_effort | 9.5000 | [8.9192, 9.9862] | `advice_audit_summary.csv:method=rule_full,median_effort` | `confidence_intervals.json:advice\|methods\|rule_full\|median_effort` |
| rule_full: robustness | 0.7997 | [0.7826, 0.8177] | `advice_audit_summary.csv:method=rule_full,robustness` | `confidence_intervals.json:advice\|methods\|rule_full\|robustness` |
| shap_top1: validity | 0.7315 | [0.7062, 0.7538] | `advice_audit_summary.csv:method=shap_top1,validity` | `confidence_intervals.json:advice\|methods\|shap_top1\|validity` |
| shap_top1: median_effort | 3.2000 | [3.0092, 3.3491] | `advice_audit_summary.csv:method=shap_top1,median_effort` | `confidence_intervals.json:advice\|methods\|shap_top1\|median_effort` |
| shap_top1: robustness | 0.7474 | [0.7280, 0.7652] | `advice_audit_summary.csv:method=shap_top1,robustness` | `confidence_intervals.json:advice\|methods\|shap_top1\|robustness` |
| shap_top2: validity | 0.9431 | [0.9300, 0.9554] | `advice_audit_summary.csv:method=shap_top2,validity` | `confidence_intervals.json:advice\|methods\|shap_top2\|validity` |
| shap_top2: median_effort | 6.6680 | [6.5170, 6.8711] | `advice_audit_summary.csv:method=shap_top2,median_effort` | `confidence_intervals.json:advice\|methods\|shap_top2\|median_effort` |
| shap_top2: robustness | 0.9460 | [0.9374, 0.9530] | `advice_audit_summary.csv:method=shap_top2,robustness` | `confidence_intervals.json:advice\|methods\|shap_top2\|robustness` |
| shap_top3: validity | 0.9754 | [0.9669, 0.9831] | `advice_audit_summary.csv:method=shap_top3,validity` | `confidence_intervals.json:advice\|methods\|shap_top3\|validity` |
| shap_top3: median_effort | 10.1370 | [10.0012, 10.4031] | `advice_audit_summary.csv:method=shap_top3,median_effort` | `confidence_intervals.json:advice\|methods\|shap_top3\|median_effort` |
| shap_top3: robustness | 0.9808 | [0.9772, 0.9843] | `advice_audit_summary.csv:method=shap_top3,robustness` | `confidence_intervals.json:advice\|methods\|shap_top3\|robustness` |
| nun: validity | 1.0000 | [1.0000, 1.0000] | `advice_audit_summary.csv:method=nun,validity` | `confidence_intervals.json:advice\|methods\|nun\|validity` |
| nun: median_effort | 4.5295 | [4.3781, 4.6815] | `advice_audit_summary.csv:method=nun,median_effort` | `confidence_intervals.json:advice\|methods\|nun\|median_effort` |
| nun: robustness | 0.7408 | [0.7273, 0.7542] | `advice_audit_summary.csv:method=nun,robustness` | `confidence_intervals.json:advice\|methods\|nun\|robustness` |
| dice: validity | 1.0000 | [1.0000, 1.0000] | `advice_audit_summary.csv:method=dice,validity` | `confidence_intervals.json:advice\|methods\|dice\|validity` |
| dice: median_effort | 3.1342 | [2.8853, 3.3085] | `advice_audit_summary.csv:method=dice,median_effort` | `confidence_intervals.json:advice\|methods\|dice\|median_effort` |
| dice: robustness | 0.9201 | [0.9131, 0.9268] | `advice_audit_summary.csv:method=dice,robustness` | `confidence_intervals.json:advice\|methods\|dice\|robustness` |
| maximal: validity | 0.9977 | [0.9946, 1.0000] | `advice_audit_summary.csv:method=maximal,validity` | `confidence_intervals.json:advice\|methods\|maximal\|validity` |
| maximal: median_effort | 19.5318 | [19.1756, 19.8583] | `advice_audit_summary.csv:method=maximal,median_effort` | `confidence_intervals.json:advice\|methods\|maximal\|median_effort` |
| maximal: robustness | 0.9938 | [0.9924, 0.9951] | `advice_audit_summary.csv:method=maximal,robustness` | `confidence_intervals.json:advice\|methods\|maximal\|robustness` |
| Old rule advice clears threshold (rule-minimum) | 0.1492 | [0.1300, 0.1677] | `advice_audit.json:old_rule_advice_clears_threshold.rule_minimum` | `confidence_intervals.json:advice\|methods\|rule_minimum\|validity` |
| Old rule advice clears threshold (rule-full) | 0.7654 | [0.7415, 0.7885] | `advice_audit.json:old_rule_advice_clears_threshold.rule_full` | `confidence_intervals.json:advice\|methods\|rule_full\|validity` |
| Risk-vs-effort Spearman rho (ours) | 0.8794 | [0.8648, 0.8920] | `confidence_intervals.json:risk_effort_spearman\|estimate` | `confidence_intervals.json:risk_effort_spearman` |

## Fix-first gain over risk-only (model-estimated delays averted)

| Metric | Value | 95% CI | Source | CI source |
|---|---|---|---|---|
| N=10 | -5.3862 | [-6.0238, -4.5084] | `confidence_intervals.json:fixfirst_gain_over_risk_only\|N=10\|estimate` | `confidence_intervals.json:fixfirst_gain_over_risk_only\|N=10` |
| N=25 | -12.1811 | [-13.7345, -11.0047] | `confidence_intervals.json:fixfirst_gain_over_risk_only\|N=25\|estimate` | `confidence_intervals.json:fixfirst_gain_over_risk_only\|N=25` |
| N=50 | -25.5048 | [-27.4658, -23.8276] | `confidence_intervals.json:fixfirst_gain_over_risk_only\|N=50\|estimate` | `confidence_intervals.json:fixfirst_gain_over_risk_only\|N=50` |
| N=100 | -47.6967 | [-50.8667, -45.1735] | `confidence_intervals.json:fixfirst_gain_over_risk_only\|N=100\|estimate` | `confidence_intervals.json:fixfirst_gain_over_risk_only\|N=100` |
| N=200 | -84.5290 | [-89.7423, -80.7714] | `confidence_intervals.json:fixfirst_gain_over_risk_only\|N=200\|estimate` | `confidence_intervals.json:fixfirst_gain_over_risk_only\|N=200` |
| N=400 | -143.2183 | [-149.5484, -136.0282] | `confidence_intervals.json:fixfirst_gain_over_risk_only\|N=400\|estimate` | `confidence_intervals.json:fixfirst_gain_over_risk_only\|N=400` |
| budget=0.02 | 42.8973 | [39.2901, 45.5940] | `confidence_intervals.json:fixfirst_gain_over_risk_only\|budget=0.02\|estimate` | `confidence_intervals.json:fixfirst_gain_over_risk_only\|budget=0.02` |
| budget=0.05 | 75.7542 | [70.1561, 79.6815] | `confidence_intervals.json:fixfirst_gain_over_risk_only\|budget=0.05\|estimate` | `confidence_intervals.json:fixfirst_gain_over_risk_only\|budget=0.05` |
| budget=0.1 | 112.1467 | [105.3349, 118.8519] | `confidence_intervals.json:fixfirst_gain_over_risk_only\|budget=0.1\|estimate` | `confidence_intervals.json:fixfirst_gain_over_risk_only\|budget=0.1` |
| budget=0.2 | 157.3466 | [146.7627, 168.1474] | `confidence_intervals.json:fixfirst_gain_over_risk_only\|budget=0.2\|estimate` | `confidence_intervals.json:fixfirst_gain_over_risk_only\|budget=0.2` |
| budget=0.3 | 182.7296 | [170.3548, 194.5233] | `confidence_intervals.json:fixfirst_gain_over_risk_only\|budget=0.3\|estimate` | `confidence_intervals.json:fixfirst_gain_over_risk_only\|budget=0.3` |
| budget=0.5 | 189.7831 | [172.5565, 205.0717] | `confidence_intervals.json:fixfirst_gain_over_risk_only\|budget=0.5\|estimate` | `confidence_intervals.json:fixfirst_gain_over_risk_only\|budget=0.5` |

## Effort-robustness frontier (12 alternative models)

| Metric | Value | 95% CI | Source | CI source |
|---|---|---|---|---|
| ours margin 0: median_effort | 0.7843 | [0.7145, 0.8943] | `frontier.json:ours\|0\|median_effort\|estimate` | `frontier.json:ours\|0\|median_effort` |
| ours margin 0: robustness | 0.5134 | [0.5011, 0.5247] | `frontier.json:ours\|0\|robustness\|estimate` | `frontier.json:ours\|0\|robustness` |
| ours margin 0: robustness_minus_dice | -0.4067 | [-0.4184, -0.3953] | `frontier.json:ours\|0\|robustness_minus_dice\|estimate` | `frontier.json:ours\|0\|robustness_minus_dice` |
| ours margin 0.025: median_effort | 0.9039 | [0.7923, 1.0000] | `frontier.json:ours\|1\|median_effort\|estimate` | `frontier.json:ours\|1\|median_effort` |
| ours margin 0.025: robustness | 0.6196 | [0.6079, 0.6303] | `frontier.json:ours\|1\|robustness\|estimate` | `frontier.json:ours\|1\|robustness` |
| ours margin 0.025: robustness_minus_dice | -0.3005 | [-0.3114, -0.2894] | `frontier.json:ours\|1\|robustness_minus_dice\|estimate` | `frontier.json:ours\|1\|robustness_minus_dice` |
| ours margin 0.05: median_effort | 1.0150 | [0.9341, 1.0943] | `frontier.json:ours\|2\|median_effort\|estimate` | `frontier.json:ours\|2\|median_effort` |
| ours margin 0.05: robustness | 0.7156 | [0.7036, 0.7261] | `frontier.json:ours\|2\|robustness\|estimate` | `frontier.json:ours\|2\|robustness` |
| ours margin 0.05: robustness_minus_dice | -0.2045 | [-0.2152, -0.1941] | `frontier.json:ours\|2\|robustness_minus_dice\|estimate` | `frontier.json:ours\|2\|robustness_minus_dice` |
| ours margin 0.1: median_effort | 1.3484 | [1.2291, 1.4325] | `frontier.json:ours\|3\|median_effort\|estimate` | `frontier.json:ours\|3\|median_effort` |
| ours margin 0.1: robustness | 0.8592 | [0.8504, 0.8679] | `frontier.json:ours\|3\|robustness\|estimate` | `frontier.json:ours\|3\|robustness` |
| ours margin 0.1: robustness_minus_dice | -0.0610 | [-0.0700, -0.0524] | `frontier.json:ours\|3\|robustness_minus_dice\|estimate` | `frontier.json:ours\|3\|robustness_minus_dice` |
| ours margin 0.15: median_effort | 1.8371 | [1.7101, 1.9604] | `frontier.json:ours\|4\|median_effort\|estimate` | `frontier.json:ours\|4\|median_effort` |
| ours margin 0.15: robustness | 0.9447 | [0.9392, 0.9501] | `frontier.json:ours\|4\|robustness\|estimate` | `frontier.json:ours\|4\|robustness` |
| ours margin 0.15: robustness_minus_dice | 0.0246 | [0.0170, 0.0321] | `frontier.json:ours\|4\|robustness_minus_dice\|estimate` | `frontier.json:ours\|4\|robustness_minus_dice` |
| ours margin 0.2: median_effort | 2.7102 | [2.5772, 2.8735] | `frontier.json:ours\|5\|median_effort\|estimate` | `frontier.json:ours\|5\|median_effort` |
| ours margin 0.2: robustness | 0.9831 | [0.9803, 0.9856] | `frontier.json:ours\|5\|robustness\|estimate` | `frontier.json:ours\|5\|robustness` |
| ours margin 0.2: robustness_minus_dice | 0.0629 | [0.0562, 0.0692] | `frontier.json:ours\|5\|robustness_minus_dice\|estimate` | `frontier.json:ours\|5\|robustness_minus_dice` |
| dice: median_effort | 3.1342 | [2.8853, 3.3085] | `frontier.json:baselines\|0\|median_effort\|estimate` | `frontier.json:baselines\|0\|median_effort` |
| dice: robustness | 0.9201 | [0.9131, 0.9268] | `frontier.json:baselines\|0\|robustness\|estimate` | `frontier.json:baselines\|0\|robustness` |
| nun: median_effort | 4.5295 | [4.3781, 4.6815] | `frontier.json:baselines\|1\|median_effort\|estimate` | `frontier.json:baselines\|1\|median_effort` |
| nun: robustness | 0.7408 | [0.7273, 0.7542] | `frontier.json:baselines\|1\|robustness\|estimate` | `frontier.json:baselines\|1\|robustness` |
| shap_top1: median_effort | 3.2000 | [3.0092, 3.3491] | `frontier.json:baselines\|2\|median_effort\|estimate` | `frontier.json:baselines\|2\|median_effort` |
| shap_top1: robustness | 0.7474 | [0.7280, 0.7652] | `frontier.json:baselines\|2\|robustness\|estimate` | `frontier.json:baselines\|2\|robustness` |
| shap_top2: median_effort | 6.6680 | [6.5170, 6.8711] | `frontier.json:baselines\|3\|median_effort\|estimate` | `frontier.json:baselines\|3\|median_effort` |
| shap_top2: robustness | 0.9460 | [0.9374, 0.9530] | `frontier.json:baselines\|3\|robustness\|estimate` | `frontier.json:baselines\|3\|robustness` |
| shap_top3: median_effort | 10.1370 | [10.0012, 10.4031] | `frontier.json:baselines\|4\|median_effort\|estimate` | `frontier.json:baselines\|4\|median_effort` |
| shap_top3: robustness | 0.9808 | [0.9772, 0.9843] | `frontier.json:baselines\|4\|robustness\|estimate` | `frontier.json:baselines\|4\|robustness` |
| rule_minimum: median_effort | 2.2120 | [2.0723, 2.3300] | `frontier.json:baselines\|5\|median_effort\|estimate` | `frontier.json:baselines\|5\|median_effort` |
| rule_minimum: robustness | 0.2235 | [0.2060, 0.2410] | `frontier.json:baselines\|5\|robustness\|estimate` | `frontier.json:baselines\|5\|robustness` |
| rule_full: median_effort | 9.5000 | [8.9192, 9.9862] | `frontier.json:baselines\|6\|median_effort\|estimate` | `frontier.json:baselines\|6\|median_effort` |
| rule_full: robustness | 0.7997 | [0.7826, 0.8177] | `frontier.json:baselines\|6\|robustness\|estimate` | `frontier.json:baselines\|6\|robustness` |
| maximal: median_effort | 19.5318 | [19.1756, 19.8583] | `frontier.json:baselines\|7\|median_effort\|estimate` | `frontier.json:baselines\|7\|median_effort` |
| maximal: robustness | 0.9938 | [0.9924, 0.9951] | `frontier.json:baselines\|7\|robustness\|estimate` | `frontier.json:baselines\|7\|robustness` |
| Smallest margin with robustness >= dice | 0.1500 | — | `frontier.json:smallest_margin_matching_reference\|margin` | — |

## Stability (10 bootstrap retrains)

| Metric | Value | 95% CI | Source | CI source |
|---|---|---|---|---|
| top1_agreement_all | 0.8255 | [0.8154, 0.8353] | `stability.json:mean.top1_agreement_all` | `confidence_intervals.json:stability\|top1_agreement_all` |
| top1_agreement_flagged | 0.8123 | [0.7997, 0.8244] | `stability.json:mean.top1_agreement_flagged` | `confidence_intervals.json:stability\|top1_agreement_flagged` |
| top_actionable_lever_agreement_flagged | 0.8922 | [0.8812, 0.9018] | `stability.json:mean.top_actionable_lever_agreement_flagged` | `confidence_intervals.json:stability\|top_actionable_lever_agreement_flagged` |
| advice_valid_share_found_only | 0.5555 | [0.5433, 0.5666] | `stability.json:mean.advice_valid_share_found_only` | `confidence_intervals.json:stability\|advice_valid_share_found_only` |

## Runtime per project (seconds)

| Metric | Value | 95% CI | Source | CI source |
|---|---|---|---|---|
| CPU | 13th Gen Intel(R) Core(TM) i7-13700H | — | `runtime.json:machine.cpu` | — |
| Python | 3.12.10 | — | `runtime.json:machine.python` | — |
| Projects timed (sample) | 200 | — | `runtime.json:n_projects` | — |
| ours: mean_seconds | 0.2801 | [0.2688, 0.2910] | `runtime.json:methods[0].mean_seconds` | `confidence_intervals.json:runtime\|ours\|mean_seconds` |
| ours: median_seconds | 0.3004 | [0.2963, 0.3022] | `runtime.json:methods[0].median_seconds` | `confidence_intervals.json:runtime\|ours\|median_seconds` |
| ours_margin_0.05: mean_seconds | 0.2917 | [0.2800, 0.3028] | `runtime.json:methods[1].mean_seconds` | `confidence_intervals.json:runtime\|ours_margin_0.05\|mean_seconds` |
| ours_margin_0.05: median_seconds | 0.2993 | [0.2948, 0.3051] | `runtime.json:methods[1].median_seconds` | `confidence_intervals.json:runtime\|ours_margin_0.05\|median_seconds` |
| rule_minimum: mean_seconds | 0.0009 | [0.0009, 0.0010] | `runtime.json:methods[2].mean_seconds` | `confidence_intervals.json:runtime\|rule_minimum\|mean_seconds` |
| rule_minimum: median_seconds | 0.0009 | [0.0009, 0.0009] | `runtime.json:methods[2].median_seconds` | `confidence_intervals.json:runtime\|rule_minimum\|median_seconds` |
| rule_full: mean_seconds | 0.0009 | [0.0009, 0.0009] | `runtime.json:methods[3].mean_seconds` | `confidence_intervals.json:runtime\|rule_full\|mean_seconds` |
| rule_full: median_seconds | 0.0009 | [0.0009, 0.0009] | `runtime.json:methods[3].median_seconds` | `confidence_intervals.json:runtime\|rule_full\|median_seconds` |
| maximal: mean_seconds | 0.0017 | [0.0017, 0.0018] | `runtime.json:methods[4].mean_seconds` | `confidence_intervals.json:runtime\|maximal\|mean_seconds` |
| maximal: median_seconds | 0.0017 | [0.0017, 0.0017] | `runtime.json:methods[4].median_seconds` | `confidence_intervals.json:runtime\|maximal\|median_seconds` |
| shap_top1: mean_seconds | 0.0059 | [0.0058, 0.0059] | `runtime.json:methods[5].mean_seconds` | `confidence_intervals.json:runtime\|shap_top1\|mean_seconds` |
| shap_top1: median_seconds | 0.0057 | [0.0057, 0.0057] | `runtime.json:methods[5].median_seconds` | `confidence_intervals.json:runtime\|shap_top1\|median_seconds` |
| shap_top2: mean_seconds | 0.0058 | [0.0057, 0.0058] | `runtime.json:methods[6].mean_seconds` | `confidence_intervals.json:runtime\|shap_top2\|mean_seconds` |
| shap_top2: median_seconds | 0.0057 | [0.0057, 0.0058] | `runtime.json:methods[6].median_seconds` | `confidence_intervals.json:runtime\|shap_top2\|median_seconds` |
| shap_top3: mean_seconds | 0.0058 | [0.0057, 0.0058] | `runtime.json:methods[7].mean_seconds` | `confidence_intervals.json:runtime\|shap_top3\|mean_seconds` |
| shap_top3: median_seconds | 0.0057 | [0.0057, 0.0057] | `runtime.json:methods[7].median_seconds` | `confidence_intervals.json:runtime\|shap_top3\|median_seconds` |
| nun: mean_seconds | 0.0007 | [0.0007, 0.0008] | `runtime.json:methods[8].mean_seconds` | `confidence_intervals.json:runtime\|nun\|mean_seconds` |
| nun: median_seconds | 0.0007 | [0.0007, 0.0008] | `runtime.json:methods[8].median_seconds` | `confidence_intervals.json:runtime\|nun\|median_seconds` |
| dice: mean_seconds | 0.1108 | [0.1071, 0.1152] | `runtime.json:methods[9].mean_seconds` | `confidence_intervals.json:runtime\|dice\|mean_seconds` |
| dice: median_seconds | 0.1030 | [0.1016, 0.1037] | `runtime.json:methods[9].median_seconds` | `confidence_intervals.json:runtime\|dice\|median_seconds` |

## Effort fairness (ours)

| Metric | Value | 95% CI | Source | CI source |
|---|---|---|---|---|
| district effort Kruskal-Wallis (all_groups) H | 25.8122 | — | `effort_fairness.json:district.tests.effort.all_groups.H` | — |
| district effort Kruskal-Wallis (all_groups) p_value | 0.1355 | — | `effort_fairness.json:district.tests.effort.all_groups.p_value` | — |
| district effort Kruskal-Wallis (all_groups) epsilon_squared | 0.0199 | — | `effort_fairness.json:district.tests.effort.all_groups.epsilon_squared` | — |
| district effort Kruskal-Wallis (all_groups) eta_squared_h | 0.0053 | — | `effort_fairness.json:district.tests.effort.all_groups.eta_squared_h` | — |
| district effort Kruskal-Wallis (reliable_groups_only) H | 25.8122 | — | `effort_fairness.json:district.tests.effort.reliable_groups_only.H` | — |
| district effort Kruskal-Wallis (reliable_groups_only) p_value | 0.1355 | — | `effort_fairness.json:district.tests.effort.reliable_groups_only.p_value` | — |
| district effort Kruskal-Wallis (reliable_groups_only) epsilon_squared | 0.0199 | — | `effort_fairness.json:district.tests.effort.reliable_groups_only.epsilon_squared` | — |
| district effort Kruskal-Wallis (reliable_groups_only) eta_squared_h | 0.0053 | — | `effort_fairness.json:district.tests.effort.reliable_groups_only.eta_squared_h` | — |
| district groups with n < 30 | none | — | `effort_fairness.json:district.unreliable_groups` | — |
| stage effort Kruskal-Wallis (all_groups) H | 38.6547 | — | `effort_fairness.json:stage.tests.effort.all_groups.H` | — |
| stage effort Kruskal-Wallis (all_groups) p_value | 0.0000 | — | `effort_fairness.json:stage.tests.effort.all_groups.p_value` | — |
| stage effort Kruskal-Wallis (all_groups) epsilon_squared | 0.0298 | — | `effort_fairness.json:stage.tests.effort.all_groups.epsilon_squared` | — |
| stage effort Kruskal-Wallis (all_groups) eta_squared_h | 0.0268 | — | `effort_fairness.json:stage.tests.effort.all_groups.eta_squared_h` | — |
| stage effort Kruskal-Wallis (reliable_groups_only) H | 38.6547 | — | `effort_fairness.json:stage.tests.effort.reliable_groups_only.H` | — |
| stage effort Kruskal-Wallis (reliable_groups_only) p_value | 0.0000 | — | `effort_fairness.json:stage.tests.effort.reliable_groups_only.p_value` | — |
| stage effort Kruskal-Wallis (reliable_groups_only) epsilon_squared | 0.0298 | — | `effort_fairness.json:stage.tests.effort.reliable_groups_only.epsilon_squared` | — |
| stage effort Kruskal-Wallis (reliable_groups_only) eta_squared_h | 0.0268 | — | `effort_fairness.json:stage.tests.effort.reliable_groups_only.eta_squared_h` | — |
| stage groups with n < 30 | none | — | `effort_fairness.json:stage.unreliable_groups` | — |

## Recourse ablation (all flagged test projects)

| Metric | Value | 95% CI | Source | CI source |
|---|---|---|---|---|
| full: validity | 1.0000 | [1.0000, 1.0000] | `ablation_recourse.json:variants[0].validity` | `confidence_intervals.json:recourse_ablation\|full\|validity` |
| full: median_effort | 1.0150 | [0.9341, 1.0943] | `ablation_recourse.json:variants[0].median_effort` | `confidence_intervals.json:recourse_ablation\|full\|median_effort` |
| full: plausible_rate | 0.8208 | [0.7992, 0.8408] | `ablation_recourse.json:variants[0].plausible_rate` | `confidence_intervals.json:recourse_ablation\|full\|plausible_rate` |
| full: immutable_violation_rate | 0.0000 | [0.0000, 0.0000] | `ablation_recourse.json:variants[0].immutable_violation_rate` | `confidence_intervals.json:recourse_ablation\|full\|immutable_violation_rate` |
| full: direction_violation_rate | 0.0000 | — | `ablation_recourse.json:variants[0].direction_violation_rate` | — |
| full: identity_violation_rate | 0.0000 | — | `ablation_recourse.json:variants[0].identity_violation_rate` | — |
| full: mean_features_changed | 1.7285 | — | `ablation_recourse.json:variants[0].mean_features_changed` | — |
| full: robustness | 0.7156 | [0.7036, 0.7261] | `ablation_recourse.json:variants[0].robustness` | `confidence_intervals.json:recourse_ablation\|full\|robustness` |
| no_tightening: validity | 1.0000 | [1.0000, 1.0000] | `ablation_recourse.json:variants[1].validity` | `confidence_intervals.json:recourse_ablation\|no_tightening\|validity` |
| no_tightening: median_effort | 1.2136 | [1.1370, 1.3223] | `ablation_recourse.json:variants[1].median_effort` | `confidence_intervals.json:recourse_ablation\|no_tightening\|median_effort` |
| no_tightening: plausible_rate | 0.7800 | [0.7577, 0.8008] | `ablation_recourse.json:variants[1].plausible_rate` | `confidence_intervals.json:recourse_ablation\|no_tightening\|plausible_rate` |
| no_tightening: immutable_violation_rate | 0.0000 | [0.0000, 0.0000] | `ablation_recourse.json:variants[1].immutable_violation_rate` | `confidence_intervals.json:recourse_ablation\|no_tightening\|immutable_violation_rate` |
| no_tightening: direction_violation_rate | 0.0000 | — | `ablation_recourse.json:variants[1].direction_violation_rate` | — |
| no_tightening: identity_violation_rate | 0.0000 | — | `ablation_recourse.json:variants[1].identity_violation_rate` | — |
| no_tightening: mean_features_changed | 1.7362 | — | `ablation_recourse.json:variants[1].mean_features_changed` | — |
| no_tightening: robustness | 0.8226 | [0.8121, 0.8324] | `ablation_recourse.json:variants[1].robustness` | `confidence_intervals.json:recourse_ablation\|no_tightening\|robustness` |
| no_margin: validity | 1.0000 | [1.0000, 1.0000] | `ablation_recourse.json:variants[2].validity` | `confidence_intervals.json:recourse_ablation\|no_margin\|validity` |
| no_margin: median_effort | 0.7843 | [0.7145, 0.8943] | `ablation_recourse.json:variants[2].median_effort` | `confidence_intervals.json:recourse_ablation\|no_margin\|median_effort` |
| no_margin: plausible_rate | 0.8377 | [0.8177, 0.8562] | `ablation_recourse.json:variants[2].plausible_rate` | `confidence_intervals.json:recourse_ablation\|no_margin\|plausible_rate` |
| no_margin: immutable_violation_rate | 0.0000 | [0.0000, 0.0000] | `ablation_recourse.json:variants[2].immutable_violation_rate` | `confidence_intervals.json:recourse_ablation\|no_margin\|immutable_violation_rate` |
| no_margin: direction_violation_rate | 0.0000 | — | `ablation_recourse.json:variants[2].direction_violation_rate` | — |
| no_margin: identity_violation_rate | 0.0000 | — | `ablation_recourse.json:variants[2].identity_violation_rate` | — |
| no_margin: mean_features_changed | 1.5923 | — | `ablation_recourse.json:variants[2].mean_features_changed` | — |
| no_margin: robustness | 0.5134 | [0.5011, 0.5247] | `ablation_recourse.json:variants[2].robustness` | `confidence_intervals.json:recourse_ablation\|no_margin\|robustness` |
| no_recompute: validity | 0.9977 | [0.9946, 1.0000] | `ablation_recourse.json:variants[3].validity` | `confidence_intervals.json:recourse_ablation\|no_recompute\|validity` |
| no_recompute: median_effort | 2.4431 | [2.3110, 2.6232] | `ablation_recourse.json:variants[3].median_effort` | `confidence_intervals.json:recourse_ablation\|no_recompute\|median_effort` |
| no_recompute: plausible_rate | 0.8885 | [0.8715, 0.9046] | `ablation_recourse.json:variants[3].plausible_rate` | `confidence_intervals.json:recourse_ablation\|no_recompute\|plausible_rate` |
| no_recompute: immutable_violation_rate | 0.0000 | [0.0000, 0.0000] | `ablation_recourse.json:variants[3].immutable_violation_rate` | `confidence_intervals.json:recourse_ablation\|no_recompute\|immutable_violation_rate` |
| no_recompute: direction_violation_rate | 0.0000 | — | `ablation_recourse.json:variants[3].direction_violation_rate` | — |
| no_recompute: identity_violation_rate | 0.1354 | — | `ablation_recourse.json:variants[3].identity_violation_rate` | — |
| no_recompute: mean_features_changed | 2.2485 | — | `ablation_recourse.json:variants[3].mean_features_changed` | — |
| no_recompute: robustness | 0.6737 | [0.6607, 0.6860] | `ablation_recourse.json:variants[3].robustness` | `confidence_intervals.json:recourse_ablation\|no_recompute\|robustness` |
| no_directions: validity | 1.0000 | [1.0000, 1.0000] | `ablation_recourse.json:variants[4].validity` | `confidence_intervals.json:recourse_ablation\|no_directions\|validity` |
| no_directions: median_effort | 1.0150 | [0.9341, 1.0943] | `ablation_recourse.json:variants[4].median_effort` | `confidence_intervals.json:recourse_ablation\|no_directions\|median_effort` |
| no_directions: plausible_rate | 0.8208 | [0.7992, 0.8408] | `ablation_recourse.json:variants[4].plausible_rate` | `confidence_intervals.json:recourse_ablation\|no_directions\|plausible_rate` |
| no_directions: immutable_violation_rate | 0.0000 | [0.0000, 0.0000] | `ablation_recourse.json:variants[4].immutable_violation_rate` | `confidence_intervals.json:recourse_ablation\|no_directions\|immutable_violation_rate` |
| no_directions: direction_violation_rate | 0.0000 | — | `ablation_recourse.json:variants[4].direction_violation_rate` | — |
| no_directions: identity_violation_rate | 0.0000 | — | `ablation_recourse.json:variants[4].identity_violation_rate` | — |
| no_directions: mean_features_changed | 1.7285 | — | `ablation_recourse.json:variants[4].mean_features_changed` | — |
| no_directions: robustness | 0.7156 | [0.7036, 0.7261] | `ablation_recourse.json:variants[4].robustness` | `confidence_intervals.json:recourse_ablation\|no_directions\|robustness` |

## Recourse ablation, fixed random sample (n = 300, seed 42); variant (e) vs full on the same sample

| Metric | Value | 95% CI | Source | CI source |
|---|---|---|---|---|
| full: validity | 1.0000 | [1.0000, 1.0000] | `ablation_recourse.json:sampled.variants[0].validity` | `confidence_intervals.json:recourse_ablation_sampled\|full\|validity` |
| full: median_effort | 1.0615 | [0.8650, 1.2967] | `ablation_recourse.json:sampled.variants[0].median_effort` | `confidence_intervals.json:recourse_ablation_sampled\|full\|median_effort` |
| full: plausible_rate | 0.8433 | [0.8000, 0.8833] | `ablation_recourse.json:sampled.variants[0].plausible_rate` | `confidence_intervals.json:recourse_ablation_sampled\|full\|plausible_rate` |
| full: immutable_violation_rate | 0.0000 | [0.0000, 0.0000] | `ablation_recourse.json:sampled.variants[0].immutable_violation_rate` | `confidence_intervals.json:recourse_ablation_sampled\|full\|immutable_violation_rate` |
| full: direction_violation_rate | 0.0000 | — | `ablation_recourse.json:sampled.variants[0].direction_violation_rate` | — |
| full: identity_violation_rate | 0.0000 | — | `ablation_recourse.json:sampled.variants[0].identity_violation_rate` | — |
| full: mean_features_changed | 1.7733 | — | `ablation_recourse.json:sampled.variants[0].mean_features_changed` | — |
| full: robustness | 0.7158 | [0.6917, 0.7386] | `ablation_recourse.json:sampled.variants[0].robustness` | `confidence_intervals.json:recourse_ablation_sampled\|full\|robustness` |
| no_locks: validity | 1.0000 | [1.0000, 1.0000] | `ablation_recourse.json:sampled.variants[1].validity` | `confidence_intervals.json:recourse_ablation_sampled\|no_locks\|validity` |
| no_locks: median_effort | 0.7559 | [0.6209, 0.9139] | `ablation_recourse.json:sampled.variants[1].median_effort` | `confidence_intervals.json:recourse_ablation_sampled\|no_locks\|median_effort` |
| no_locks: plausible_rate | 0.8033 | [0.7600, 0.8467] | `ablation_recourse.json:sampled.variants[1].plausible_rate` | `confidence_intervals.json:recourse_ablation_sampled\|no_locks\|plausible_rate` |
| no_locks: immutable_violation_rate | 0.2500 | [0.2033, 0.2967] | `ablation_recourse.json:sampled.variants[1].immutable_violation_rate` | `confidence_intervals.json:recourse_ablation_sampled\|no_locks\|immutable_violation_rate` |
| no_locks: direction_violation_rate | 0.0000 | — | `ablation_recourse.json:sampled.variants[1].direction_violation_rate` | — |
| no_locks: identity_violation_rate | 0.0000 | — | `ablation_recourse.json:sampled.variants[1].identity_violation_rate` | — |
| no_locks: mean_features_changed | 1.7567 | — | `ablation_recourse.json:sampled.variants[1].mean_features_changed` | — |
| no_locks: robustness | 0.7111 | [0.6869, 0.7342] | `ablation_recourse.json:sampled.variants[1].robustness` | `confidence_intervals.json:recourse_ablation_sampled\|no_locks\|robustness` |
