# Approaches 4 + 5 (MechMix): development assays only

These are exploratory development results. Held-out assays have not been run. Each number comes from `scripts/run_mechmix.py` (score in each JSON) and `scripts/summarize_mechmix.py`.


## Identifiability (simulated data with known z)

AUROC of z recovery: median 1.000; 18/21 assays pass the pre-registered 0.8 gate. Failing or undefined (too few mutated positions): Kobori_2015_ribozyme_tw (AUROC nan, 5 positions), Peri_2022_ribozyme (AUROC nan, 7 positions), Soo_2021_ribozyme (AUROC 0.50, 8 positions). These are excluded from the T3 biological summaries.


## T1: 5-fold CV, held-out log predictive density per variant (higher is better)

| assay                          |   t1_lpd_mixture |   t1_lpd_ensemble_only |   t1_lpd_site_only |   t1_lpd_additive_ge |   t1_gain_vs_best_switchoff |
|:-------------------------------|-----------------:|-----------------------:|-------------------:|---------------------:|----------------------------:|
| Domingo_2018_tRNA              |           -1.338 |                 -1.377 |             -1.274 |               -1.374 |                      -0.064 |
| Guy_2014_tRNA                  |           -1.169 |                 -1.35  |             -1.234 |               -1.009 |                       0.065 |
| Janzen_2022_fam1a1_ribozyme    |           -1.137 |                 -1.419 |             -1.172 |               -0.896 |                       0.034 |
| Janzen_2022_fam1b1_ribozyme    |           -1.195 |                 -1.369 |             -1.206 |               -0.81  |                       0.011 |
| Janzen_2022_fam21_ribozyme     |           -1.147 |                 -1.408 |             -1.172 |               -0.791 |                       0.026 |
| Janzen_2022_fam22_ribozyme     |           -1.246 |                 -1.419 |             -1.249 |               -0.708 |                       0.002 |
| Janzen_2022_fam31_ribozyme     |           -1.389 |                 -1.419 |             -1.25  |               -0.97  |                      -0.139 |
| Kobori_2015_ribozyme_tw        |           -1.317 |                 -1.431 |             -1.219 |               -1.101 |                      -0.098 |
| Kobori_2016_osa_ribozyme       |           -1.063 |                 -1.409 |             -1.117 |               -0.408 |                       0.054 |
| Li_2016_tRNA                   |           -1.199 |                 -1.379 |             -1.245 |               -0.841 |                       0.046 |
| McRae_2024_5tu_ribozyme        |           -1.101 |                 -1.41  |             -1.143 |               -0.61  |                       0.042 |
| McRae_2024_t1_ribozyme         |           -1.177 |                 -1.402 |             -1.201 |               -0.491 |                       0.024 |
| Peri_2022_ribozyme             |           -1.025 |                 -1.39  |             -1.19  |               -0.57  |                       0.166 |
| Pitt_2010_ribozyme             |           -1.351 |                 -1.432 |             -1.276 |          -491556     |                      -0.075 |
| Roberts_2023_hh_ribozyme       |           -1.056 |                 -1.402 |             -1.163 |               -0.802 |                       0.107 |
| Roberts_2023_tw_ribozyme       |           -1.125 |                 -1.415 |             -1.165 |               -0.672 |                       0.04  |
| Soo_2021_ribozyme              |           -1.287 |                 -1.293 |             -1.292 |               -1.207 |                       0.005 |
| Tome_2014_NELFE_aptamer        |           -1.173 |                 -1.412 |             -1.183 |               -0.818 |                       0.01  |
| Zhang_2024_OR4K15_ribozyme     |           -1.094 |                 -1.403 |             -1.095 |               -0.79  |                       0.001 |
| Zhang_2024_line1_full_ribozyme |           -1.027 |                 -1.402 |             -1.031 |               -0.808 |                       0.004 |
| Zhang_2024_line1_mini_ribozyme |           -1.182 |                 -1.369 |             -1.217 |               -0.844 |                       0.035 |

Mixture beats both switch-offs in 17/21 assays; median gain 0.024 [0.004, 0.040] (bootstrap over assays). The additive per-mutation model beats the mixture in 19/21.


## T2: fit on singles only, predict doubles (13 assays with >= 500 doubles)

Spearman with measured doubles:

| assay                          |   t2_rho_mechmix |   t2_rho_ensemble_only |   t2_rho_mfe_only |   t2_rho_additive |   t2_rho_additive+ensemble_epistasis |   t2_rho_additive+gated_epistasis |   t2_rho_evo2 |
|:-------------------------------|-----------------:|-----------------------:|------------------:|------------------:|-------------------------------------:|----------------------------------:|--------------:|
| Guy_2014_tRNA                  |            0.364 |                  0.328 |             0.075 |             0.678 |                                0.676 |                             0.678 |         0.36  |
| Janzen_2022_fam1a1_ribozyme    |            0.548 |                 -0.026 |            -0.097 |             0.564 |                                0.571 |                             0.579 |         0.182 |
| Janzen_2022_fam1b1_ribozyme    |            0.473 |                  0.304 |            -0.068 |             0.636 |                                0.608 |                             0.635 |         0.083 |
| Janzen_2022_fam21_ribozyme     |            0.339 |                  0.098 |            -0.111 |             0.556 |                                0.557 |                             0.556 |        -0.388 |
| Janzen_2022_fam31_ribozyme     |            0.335 |                 -0.39  |            -0.45  |             0.526 |                                0.508 |                             0.522 |        -0.228 |
| Kobori_2016_osa_ribozyme       |            0.643 |                 -0.045 |            -0.272 |             0.837 |                                0.826 |                             0.825 |         0.376 |
| McRae_2024_5tu_ribozyme        |            0.733 |                  0.105 |            -0.04  |             0.884 |                                0.884 |                             0.884 |        -0.049 |
| McRae_2024_t1_ribozyme         |            0.152 |                  0.173 |             0.024 |             0.789 |                                0.771 |                             0.776 |         0.02  |
| Roberts_2023_hh_ribozyme       |            0.739 |                  0.161 |            -0.045 |             0.791 |                                0.802 |                             0.802 |         0.398 |
| Roberts_2023_tw_ribozyme       |            0.685 |                  0.077 |            -0.2   |             0.856 |                                0.857 |                             0.857 |         0.333 |
| Tome_2014_NELFE_aptamer        |            0.14  |                  0.102 |            -0.165 |             0.804 |                                0.746 |                             0.746 |         0.014 |
| Zhang_2024_line1_full_ribozyme |            0.697 |                  0.146 |             0.196 |             0.795 |                                0.788 |                             0.787 |         0.023 |
| Zhang_2024_line1_mini_ribozyme |            0.625 |                  0.289 |            -0.07  |             0.775 |                                0.788 |                             0.78  |        -0.092 |

Medians:

|                                    |   median |
|:-----------------------------------|---------:|
| t2_rho_mechmix                     |    0.548 |
| t2_rho_ensemble_only               |    0.105 |
| t2_rho_mfe_only                    |   -0.07  |
| t2_rho_additive                    |    0.789 |
| t2_rho_additive+ensemble_epistasis |    0.771 |
| t2_rho_additive+gated_epistasis    |    0.776 |
| t2_rho_evo2                        |    0.023 |


Partial Spearman with doubles given the additive prediction (information beyond additivity):

| assay                          |   t2_partial_mechmix |   t2_partial_ensemble_only |   t2_partial_mfe_only |   t2_partial_additive+ensemble_epistasis |   t2_partial_additive+gated_epistasis |   t2_partial_evo2 |
|:-------------------------------|---------------------:|---------------------------:|----------------------:|-----------------------------------------:|--------------------------------------:|------------------:|
| Guy_2014_tRNA                  |                0.083 |                      0.08  |                -0.002 |                                    0.057 |                                 0.028 |             0.12  |
| Janzen_2022_fam1a1_ribozyme    |                0.196 |                      0.099 |                 0.127 |                                    0.146 |                                 0.165 |             0.102 |
| Janzen_2022_fam1b1_ribozyme    |               -0.11  |                      0.099 |                 0.065 |                                   -0.115 |                                 0.019 |             0.032 |
| Janzen_2022_fam21_ribozyme     |               -0.034 |                      0.06  |                -0.07  |                                    0.089 |                                 0.029 |            -0.38  |
| Janzen_2022_fam31_ribozyme     |               -0.164 |                     -0.272 |                -0.313 |                                   -0.028 |                                 0.046 |            -0.131 |
| Kobori_2016_osa_ribozyme       |                0.367 |                      0.147 |                -0.066 |                                    0.097 |                                 0.086 |             0.148 |
| McRae_2024_5tu_ribozyme        |                0.128 |                      0.087 |                -0.093 |                                    0.077 |                                 0.06  |            -0.125 |
| McRae_2024_t1_ribozyme         |                0.126 |                      0.142 |                 0.192 |                                    0.199 |                                 0.154 |             0.054 |
| Roberts_2023_hh_ribozyme       |                0.292 |                      0.259 |                 0.125 |                                    0.215 |                                 0.216 |             0.173 |
| Roberts_2023_tw_ribozyme       |                0.132 |                      0.073 |                -0.013 |                                    0.118 |                                 0.122 |             0.122 |
| Tome_2014_NELFE_aptamer        |                0.018 |                     -0.002 |                -0.055 |                                   -0.008 |                                -0.017 |             0.018 |
| Zhang_2024_line1_full_ribozyme |                0.288 |                      0.069 |                 0.137 |                                    0.076 |                                 0.062 |             0.011 |
| Zhang_2024_line1_mini_ribozyme |                0.048 |                      0.018 |                -0.064 |                                    0.253 |                                 0.18  |            -0.056 |

Medians:

|                                        |   median |
|:---------------------------------------|---------:|
| t2_partial_mechmix                     |    0.126 |
| t2_partial_ensemble_only               |    0.08  |
| t2_partial_mfe_only                    |   -0.013 |
| t2_partial_additive+ensemble_epistasis |    0.089 |
| t2_partial_additive+gated_epistasis    |    0.062 |
| t2_partial_evo2                        |    0.032 |


Predicted interaction vs measured epistasis (Spearman):

| assay                          |   t2_eps_ensemble_dS |   t2_eps_gated_dS |   t2_eps_mfe_dS4 |   t2_eps_evo2_ds |
|:-------------------------------|---------------------:|------------------:|-----------------:|-----------------:|
| Guy_2014_tRNA                  |                0.018 |             0.018 |           -0.019 |           -0.033 |
| Janzen_2022_fam1a1_ribozyme    |                0.072 |            -0.028 |           -0.157 |            0.066 |
| Janzen_2022_fam1b1_ribozyme    |                0.011 |            -0.015 |            0.03  |           -0.017 |
| Janzen_2022_fam21_ribozyme     |                0.189 |            -0.01  |           -0.248 |            0.004 |
| Janzen_2022_fam31_ribozyme     |               -0.102 |             0.018 |            0.087 |            0.075 |
| Kobori_2016_osa_ribozyme       |                0.036 |             0.062 |            0.001 |           -0.094 |
| McRae_2024_5tu_ribozyme        |                0.012 |             0.02  |           -0.024 |            0.052 |
| McRae_2024_t1_ribozyme         |                0.066 |             0.066 |           -0.064 |           -0.017 |
| Roberts_2023_hh_ribozyme       |                0.197 |             0.169 |           -0.157 |           -0.215 |
| Roberts_2023_tw_ribozyme       |                0.05  |             0.041 |           -0.032 |            0.067 |
| Tome_2014_NELFE_aptamer        |               -0.072 |            -0.075 |            0.052 |            0.023 |
| Zhang_2024_line1_full_ribozyme |                0.042 |             0.043 |           -0.027 |           -0.007 |
| Zhang_2024_line1_mini_ribozyme |                0.193 |             0.196 |           -0.088 |            0.043 |

Medians:

|                    |   median |
|:-------------------|---------:|
| t2_eps_ensemble_dS |    0.042 |
| t2_eps_gated_dS    |    0.02  |
| t2_eps_mfe_dS4     |   -0.027 |
| t2_eps_evo2_ds     |    0.004 |


Rescue AUROC (all rescue events / pair-restoring only / distal only):

| assay                          |   n_rescue |   n_rescue_pair_restoring |   t2_rescue_ensemble_dS |   t2_rescue_gated_dS |   t2_rescue_mfe_dS4 |   t2_rescue_evo2_ds |   t2_rescue_pair_restoring_ensemble_dS |   t2_rescue_pair_restoring_gated_dS |   t2_rescue_pair_restoring_mfe_dS4 |   t2_rescue_pair_restoring_evo2_ds |   t2_rescue_distal_ensemble_dS |   t2_rescue_distal_gated_dS |   t2_rescue_distal_mfe_dS4 |   t2_rescue_distal_evo2_ds |
|:-------------------------------|-----------:|--------------------------:|------------------------:|---------------------:|--------------------:|--------------------:|---------------------------------------:|------------------------------------:|-----------------------------------:|-----------------------------------:|-------------------------------:|----------------------------:|---------------------------:|---------------------------:|
| Guy_2014_tRNA                  |        208 |                         8 |                   0.506 |                0.51  |               0.493 |               0.534 |                                  0.999 |                               0.952 |                              0.499 |                              0.987 |                          0.486 |                       0.492 |                      0.492 |                      0.516 |
| Janzen_2022_fam1a1_ribozyme    |         43 |                         0 |                   0.469 |                0.439 |               0.5   |               0.532 |                                nan     |                             nan     |                            nan     |                            nan     |                          0.469 |                       0.439 |                      0.5   |                      0.532 |
| Janzen_2022_fam1b1_ribozyme    |         43 |                         0 |                   0.622 |                0.465 |               0.453 |               0.478 |                                nan     |                             nan     |                            nan     |                            nan     |                          0.622 |                       0.465 |                      0.453 |                      0.478 |
| Janzen_2022_fam21_ribozyme     |         43 |                         0 |                   0.696 |                0.503 |               0.387 |               0.425 |                                nan     |                             nan     |                            nan     |                            nan     |                          0.696 |                       0.503 |                      0.387 |                      0.425 |
| Janzen_2022_fam31_ribozyme     |         43 |                         0 |                   0.462 |                0.527 |               0.532 |               0.563 |                                nan     |                             nan     |                            nan     |                            nan     |                          0.462 |                       0.527 |                      0.532 |                      0.563 |
| Kobori_2016_osa_ribozyme       |        271 |                         7 |                   0.602 |                0.625 |               0.489 |               0.438 |                                  1     |                               1     |                              0.904 |                              0.442 |                          0.591 |                       0.615 |                      0.478 |                      0.438 |
| McRae_2024_5tu_ribozyme        |        215 |                         4 |                   0.479 |                0.522 |               0.498 |               0.546 |                                  1     |                               0.89  |                              0.978 |                              0.597 |                          0.469 |                       0.515 |                      0.489 |                      0.545 |
| McRae_2024_t1_ribozyme         |        257 |                         6 |                   0.565 |                0.565 |               0.479 |               0.474 |                                  1     |                               1     |                              0.838 |                              0.51  |                          0.555 |                       0.555 |                      0.471 |                      0.473 |
| Roberts_2023_hh_ribozyme       |        198 |                        13 |                   0.56  |                0.557 |               0.523 |               0.408 |                                  0.996 |                               0.912 |                              0.915 |                              0.882 |                          0.53  |                       0.532 |                      0.495 |                      0.375 |
| Roberts_2023_tw_ribozyme       |        224 |                         6 |                   0.522 |                0.524 |               0.505 |               0.642 |                                  1     |                               0.996 |                              0.477 |                              0.721 |                          0.509 |                       0.511 |                      0.505 |                      0.64  |
| Tome_2014_NELFE_aptamer        |         31 |                         0 |                   0.51  |                0.513 |               0.463 |               0.539 |                                nan     |                             nan     |                            nan     |                            nan     |                          0.51  |                       0.513 |                      0.463 |                      0.539 |
| Zhang_2024_line1_full_ribozyme |        337 |                         4 |                   0.513 |                0.569 |               0.524 |               0.429 |                                  1     |                               0.711 |                              1     |                              0.44  |                          0.507 |                       0.567 |                      0.518 |                      0.429 |
| Zhang_2024_line1_mini_ribozyme |        227 |                        13 |                   0.671 |                0.633 |               0.426 |               0.497 |                                  0.998 |                               0.973 |                              0.912 |                              0.645 |                          0.651 |                       0.613 |                      0.397 |                      0.488 |

Medians:

|                                      |   median |
|:-------------------------------------|---------:|
| t2_rescue_ensemble_dS                |    0.522 |
| t2_rescue_gated_dS                   |    0.524 |
| t2_rescue_mfe_dS4                    |    0.493 |
| t2_rescue_evo2_ds                    |    0.497 |
| t2_rescue_pair_restoring_ensemble_dS |    1     |
| t2_rescue_pair_restoring_gated_dS    |    0.963 |
| t2_rescue_pair_restoring_mfe_dS4     |    0.908 |
| t2_rescue_pair_restoring_evo2_ds     |    0.621 |
| t2_rescue_distal_ensemble_dS         |    0.51  |
| t2_rescue_distal_gated_dS            |    0.515 |
| t2_rescue_distal_mfe_dS4             |    0.489 |
| t2_rescue_distal_evo2_ds             |    0.488 |

Pair-restoring share of rescue events: 61.0/2140.0 (2.9%).


## T3: biology (assays passing the identifiability gate)

| assay                          | rna_type   | ref   |    pi |   site_effect_y |   frac_site_positions |   frac_deleterious_at_site |   frac_site_paired |   frac_site_unpaired |   q_vs_conservation |
|:-------------------------------|:-----------|:------|------:|----------------:|----------------------:|---------------------------:|-------------------:|---------------------:|--------------------:|
| Domingo_2018_tRNA              | tRNA       | rfam  | 0.685 |           0     |                 0.7   |                      0.5   |              0.75  |                0.5   |              -0.4   |
| Guy_2014_tRNA                  | tRNA       | rfam  | 0.394 |          -1.535 |                 0.394 |                      0.574 |              0.3   |                0.516 |               0.542 |
| Janzen_2022_fam1a1_ribozyme    | Ribozyme   | mfe   | 0.476 |          -1.811 |                 0.476 |                      1     |              0.357 |                0.714 |             nan     |
| Janzen_2022_fam1b1_ribozyme    | Ribozyme   | mfe   | 0.571 |          -0.774 |                 0.571 |                      1     |              0.636 |                0.5   |             nan     |
| Janzen_2022_fam21_ribozyme     | Ribozyme   | mfe   | 0.333 |          -0.769 |                 0.333 |                      0.688 |              0.143 |                0.714 |             nan     |
| Janzen_2022_fam22_ribozyme     | Ribozyme   | mfe   | 0.333 |          -0.934 |                 0.333 |                      0.75  |              0.267 |                0.5   |             nan     |
| Janzen_2022_fam31_ribozyme     | Ribozyme   | mfe   | 0.524 |          -0.761 |                 0.524 |                      0.938 |              0.125 |                0.769 |             nan     |
| Kobori_2016_osa_ribozyme       | Ribozyme   | rfam  | 0.479 |          -1.445 |                 0.479 |                      0.895 |              0.105 |                0.724 |             nan     |
| Li_2016_tRNA                   | tRNA       | rfam  | 0.391 |          -0.952 |                 0.391 |                      0.904 |              0.25  |                0.586 |               0.473 |
| McRae_2024_5tu_ribozyme        | Ribozyme   | mfe   | 0.374 |          -1.355 |                 0.371 |                      0.885 |              0.287 |                0.484 |             nan     |
| McRae_2024_t1_ribozyme         | Ribozyme   | mfe   | 0.31  |          -1.285 |                 0.311 |                      0.842 |              0.207 |                0.472 |             nan     |
| Pitt_2010_ribozyme             | Ribozyme   | mfe   | 0.456 |          -1.101 |                 0.463 |                      0.951 |              0.486 |                0.412 |             nan     |
| Roberts_2023_hh_ribozyme       | Ribozyme   | rfam  | 0.289 |          -1.495 |                 0.289 |                      0.794 |              0.15  |                0.4   |             nan     |
| Roberts_2023_tw_ribozyme       | Ribozyme   | rfam  | 0.5   |          -1.264 |                 0.5   |                      0.917 |              0.214 |                0.618 |             nan     |
| Tome_2014_NELFE_aptamer        | Aptamer    | mfe   | 0.343 |          -1.441 |                 0.343 |                      0.868 |              0.389 |                0.294 |             nan     |
| Zhang_2024_OR4K15_ribozyme     | Ribozyme   | mfe   | 0.193 |          -1.399 |                 0.193 |                      0.74  |              0.3   |                0.086 |             nan     |
| Zhang_2024_line1_full_ribozyme | Ribozyme   | mfe   | 0.226 |          -1.338 |                 0.226 |                      0.864 |              0.265 |                0.146 |             nan     |
| Zhang_2024_line1_mini_ribozyme | Ribozyme   | mfe   | 0.457 |          -1.286 |                 0.457 |                      0.795 |              0.5   |                0.389 |             nan     |

Median fraction of positions called site: 0.39; median fraction of deleterious singles (bottom quartile) at site positions: 0.87. Site calls are more frequent at unpaired than paired reference positions in 11/18 assays (Rfam references: 5/6).


Pre-registered pooled anticodon test: 3 anticodon positions with data (Li_2016 only; Domingo_2018 and Guy_2014 have no single/double mutants at the anticodon), median P(site) 1.00 vs 0.00 elsewhere, one-sided Mann-Whitney p = 0.015.



tRNA anticodon sanity check (pre-registered, development):

| assay             | anticodon   | anticodon_q        |   anticodon_p |
|:------------------|:------------|:-------------------|--------------:|
| Domingo_2018_tRNA | CCU         | [None, None, None] |   nan         |
| Guy_2014_tRNA     | UUA         | [None, None, None] |   nan         |
| Li_2016_tRNA      | CCU         | [1.0, 1.0, 1.0]    |     0.0199924 |
# Approach 5 robustness checks (development, exploratory)

Rescue = one single in the bottom quartile and the double beating both singles by >= 0.5 SD (no additive model involved).

| assay                          |   n_doubles |   n_eligible |   n_rescue |   n_rescue_restoring |   rescue_auroc_ens |   rescue_auroc_mfe |   rescue_auroc_evo2 |   rescue_auroc_distal_ens |   rescue_auroc_distal_mfe |   rescue_auroc_distal_evo2 |
|:-------------------------------|------------:|-------------:|-----------:|---------------------:|-------------------:|-------------------:|--------------------:|--------------------------:|--------------------------:|---------------------------:|
| Guy_2014_tRNA                  |        9349 |         4154 |        112 |                    8 |              0.533 |              0.501 |               0.555 |                     0.498 |                     0.501 |                      0.522 |
| Janzen_2022_fam1a1_ribozyme    |        1890 |          848 |         32 |                    0 |              0.509 |              0.496 |               0.54  |                     0.509 |                     0.496 |                      0.54  |
| Janzen_2022_fam1b1_ribozyme    |        1890 |          849 |         22 |                    0 |              0.552 |              0.492 |               0.536 |                     0.552 |                     0.492 |                      0.536 |
| Janzen_2022_fam21_ribozyme     |        1890 |          847 |         24 |                    0 |              0.728 |              0.199 |               0.356 |                     0.728 |                     0.199 |                      0.356 |
| Janzen_2022_fam22_ribozyme     |        1890 |          848 |          8 |                    0 |              0.841 |              0.351 |               0.578 |                     0.841 |                     0.351 |                      0.578 |
| Janzen_2022_fam31_ribozyme     |        1890 |          849 |         62 |                    0 |              0.383 |              0.582 |               0.507 |                     0.383 |                     0.582 |                      0.507 |
| Li_2016_tRNA                   |       12985 |         5701 |         17 |                    2 |              0.689 |              0.447 |               0.721 |                     0.647 |                     0.384 |                      0.684 |
| Roberts_2023_hh_ribozyme       |        8910 |         3949 |         11 |                    4 |              0.759 |              0.71  |               0.558 |                     0.623 |                     0.612 |                      0.471 |
| Roberts_2023_tw_ribozyme       |       10152 |         4462 |          8 |                    0 |              0.384 |              0.615 |               0.63  |                     0.384 |                     0.615 |                      0.63  |
| Tome_2014_NELFE_aptamer        |        2442 |          605 |          6 |                    0 |              0.373 |              0.627 |               0.802 |                     0.373 |                     0.627 |                      0.802 |
| Zhang_2024_line1_mini_ribozyme |        9293 |         4522 |         41 |                    9 |              0.775 |              0.501 |               0.51  |                     0.712 |                     0.366 |                      0.474 |
| Zhang_2024_line1_full_ribozyme |       17587 |         6732 |         60 |                    5 |              0.544 |              0.509 |               0.51  |                     0.502 |                     0.465 |                      0.516 |
| Zhang_2024_OR4K15_ribozyme     |       14122 |         5269 |        129 |                    7 |              0.619 |              0.502 |               0.548 |                     0.597 |                     0.474 |                      0.535 |
| McRae_2024_5tu_ribozyme        |       10443 |         4295 |          4 |                    3 |              1     |              0.727 |               0.442 |                     0.999 |                     0     |                      0.379 |
| McRae_2024_t1_ribozyme         |       17027 |         5126 |          5 |                    3 |              0.682 |              0.604 |               0.496 |                     0.207 |                     0.481 |                      0.508 |
| Kobori_2016_osa_ribozyme       |       10152 |         4672 |          5 |                    0 |              0.531 |              0.41  |               0.673 |                     0.531 |                     0.41  |                      0.673 |


Pair-restoring share of rescues: 41/546 (7.5%).


Plain additive baseline y_A + y_B, plus lambda x interaction (lambda leave-one-assay-out MLE):

| assay                          |   rho_additive |   rho_add+ens |   rho_add+mfe |   rho_add+evo2 |   gain_ens |   gain_mfe |   gain_evo2 |   partial_ens |   partial_mfe |   partial_evo2 |   eps_spearman_ens |   eps_spearman_mfe |   eps_spearman_evo2 |
|:-------------------------------|---------------:|--------------:|--------------:|---------------:|-----------:|-----------:|------------:|--------------:|--------------:|---------------:|-------------------:|-------------------:|--------------------:|
| Guy_2014_tRNA                  |          0.704 |         0.706 |         0.694 |          0.704 |      0.002 |     -0.009 |           0 |         0.028 |        -0.019 |         -0.017 |              0.053 |             -0.025 |               0.083 |
| Janzen_2022_fam1a1_ribozyme    |          0.657 |         0.665 |         0.674 |          0.657 |      0.007 |      0.017 |           0 |         0.184 |        -0.217 |         -0.006 |              0.265 |             -0.215 |              -0.118 |
| Janzen_2022_fam1b1_ribozyme    |          0.631 |         0.628 |         0.619 |          0.631 |     -0.003 |     -0.013 |           0 |        -0.071 |         0.08  |         -0.01  |              0.051 |             -0.036 |              -0.073 |
| Janzen_2022_fam21_ribozyme     |          0.542 |         0.549 |         0.554 |          0.542 |      0.007 |      0.013 |           0 |         0.133 |        -0.14  |         -0.019 |              0.268 |             -0.298 |              -0.024 |
| Janzen_2022_fam22_ribozyme     |          0.659 |         0.662 |         0.657 |          0.659 |      0.003 |     -0.002 |          -0 |         0.045 |         0.018 |          0.118 |              0.229 |             -0.179 |               0.077 |
| Janzen_2022_fam31_ribozyme     |          0.521 |         0.514 |         0.499 |          0.52  |     -0.007 |     -0.022 |          -0 |        -0.049 |         0.032 |          0.106 |              0.11  |             -0.142 |               0.08  |
| Li_2016_tRNA                   |          0.76  |         0.761 |         0.756 |          0.76  |      0.001 |     -0.004 |          -0 |        -0.008 |        -0.02  |          0.01  |              0.021 |             -0.011 |               0.114 |
| Roberts_2023_hh_ribozyme       |          0.822 |         0.829 |         0.82  |          0.822 |      0.008 |     -0.002 |           0 |         0.183 |        -0.104 |         -0.036 |              0.171 |             -0.11  |               0.033 |
| Roberts_2023_tw_ribozyme       |          0.852 |         0.854 |         0.824 |          0.852 |      0.002 |     -0.028 |           0 |         0.045 |        -0.035 |          0.008 |              0.055 |             -0.037 |               0.061 |
| Tome_2014_NELFE_aptamer        |          0.857 |         0.854 |         0.843 |          0.856 |     -0.002 |     -0.013 |          -0 |        -0.042 |         0.079 |          0.031 |             -0.028 |              0.085 |              -0.052 |
| Zhang_2024_line1_mini_ribozyme |          0.759 |         0.77  |         0.759 |          0.759 |      0.011 |     -0     |          -0 |         0.215 |        -0.089 |          0.031 |              0.185 |             -0.085 |               0.046 |
| Zhang_2024_line1_full_ribozyme |          0.815 |         0.814 |         0.803 |          0.815 |     -0.001 |     -0.013 |          -0 |        -0.003 |         0.022 |          0.07  |              0.004 |              0.01  |               0.021 |
| Zhang_2024_OR4K15_ribozyme     |          0.759 |         0.758 |         0.752 |          0.759 |     -0     |     -0.006 |          -0 |         0.049 |         0.027 |         -0.01  |             -0.009 |              0.084 |              -0.039 |
| McRae_2024_5tu_ribozyme        |          0.87  |         0.871 |         0.868 |          0.87  |      0.001 |     -0.002 |          -0 |         0.035 |        -0.014 |          0.039 |              0.012 |             -0.014 |               0.05  |
| McRae_2024_t1_ribozyme         |          0.908 |         0.912 |         0.907 |          0.908 |      0.004 |     -0.001 |          -0 |         0.094 |        -0.021 |          0.013 |              0.075 |             -0.017 |               0.018 |
| Kobori_2016_osa_ribozyme       |          0.886 |         0.892 |         0.885 |          0.886 |      0.006 |     -0.001 |          -0 |         0.128 |        -0.083 |         -0.008 |              0.118 |             -0.111 |               0.079 |


Medians:

|                          |    median |
|:-------------------------|----------:|
| n_doubles                | 9321      |
| n_eligible               | 4224.5    |
| n_rescue                 |   19.5    |
| n_rescue_restoring       |    1      |
| rescue_auroc_ens         |    0.5857 |
| rescue_auroc_distal_ens  |    0.5415 |
| rescue_auroc_mfe         |    0.5016 |
| rescue_auroc_distal_mfe  |    0.4776 |
| rescue_auroc_evo2        |    0.5441 |
| rescue_auroc_distal_evo2 |    0.5285 |
| rho_additive             |    0.7598 |
| lambda_loao_ens          |    0.3537 |
| rho_add+ens              |    0.7658 |
| gain_ens                 |    0.0021 |
| eps_spearman_ens         |    0.0649 |
| partial_ens              |    0.0452 |
| lambda_loao_mfe          |   -0.4188 |
| rho_add+mfe              |    0.7578 |
| gain_mfe                 |   -0.0032 |
| eps_spearman_mfe         |   -0.0365 |
| partial_mfe              |   -0.0196 |
| lambda_loao_evo2         |   -0.0076 |
| rho_add+evo2             |    0.7597 |
| gain_evo2                |   -0      |
| eps_spearman_evo2        |    0.0395 |
| partial_evo2             |    0.009  |


Assays where adding the interaction improves on additive: ens: 11/16, mfe: 2/16, evo2: 6/16