# Foundation, development assays only (21)

Signed Spearman, all scored variants. Median over assays:

| score       |   median_rho |
|:------------|-------------:|
| soft_0.5    |        0.201 |
| soft_1.0    |        0.199 |
| soft_2.0    |        0.189 |
| pssm        |        0.183 |
| lm_NT       |        0.165 |
| S2_struct   |        0.161 |
| S3          |        0.145 |
| lm_RNA-FM   |        0.138 |
| lm_RNAErnie |        0.133 |
| S2          |        0.128 |
| lm_evo2     |        0.071 |
| lm_evo1.5   |        0.052 |
| lm_rinalmo  |        0.045 |
| lm_GenSLM   |        0.014 |
| lm_evo1     |        0.011 |
| S1          |       -0.029 |
| S4          |       -0.039 |

Best LM on dev (pre-registered rule): **lm_NT**

MechMix ensemble score (pre-registered rule, median dev Spearman on 1-2 substitution variants): **soft_2.0**

| score    |   median_rho_le2 |
|:---------|-----------------:|
| S2       |            0.106 |
| S3       |            0.082 |
| soft_0.5 |            0.124 |
| soft_1.0 |            0.136 |
| soft_2.0 |            0.149 |

S3 vs best LM per assay:

| assay                          | rna_type   |     n | ref_src      |     S3 | S3_ci          |   S3_perm_p |   best_soft |   best_lm |   partial_S3_given_lm |
|:-------------------------------|:-----------|------:|:-------------|-------:|:---------------|------------:|------------:|----------:|----------------------:|
| Domingo_2018_tRNA              | tRNA       |  4175 | rfam         |  0.127 | [0.10, 0.15]   |       0.005 |       0.245 |     0.284 |                 0.135 |
| Guy_2014_tRNA                  | tRNA       | 14562 | rfam         |  0.145 | [0.13, 0.16]   |       0.005 |       0.368 |     0.241 |                 0.081 |
| Janzen_2022_fam1a1_ribozyme    | Ribozyme   |  1953 | mfe_fallback | -0.14  | [-0.18, -0.09] |       0.005 |      -0.011 |     0.089 |                -0.14  |
| Janzen_2022_fam1b1_ribozyme    | Ribozyme   |  1953 | mfe_fallback |  0.149 | [0.11, 0.19]   |       0.005 |       0.31  |     0.102 |                 0.145 |
| Janzen_2022_fam21_ribozyme     | Ribozyme   |  1953 | mfe_fallback | -0.234 | [-0.27, -0.19] |       0.005 |       0.113 |     0.288 |                -0.221 |
| Janzen_2022_fam22_ribozyme     | Ribozyme   |  1953 | mfe_fallback |  0.065 | [0.02, 0.11]   |       0.005 |      -0.039 |     0.125 |                 0.075 |
| Janzen_2022_fam31_ribozyme     | Ribozyme   |  1953 | mfe_fallback | -0.456 | [-0.49, -0.42] |       0.005 |      -0.376 |     0.176 |                -0.437 |
| Kobori_2015_ribozyme_tw        | Ribozyme   |  1023 | rfam         |  0.002 | [-0.06, 0.06]  |       0.945 |       0.107 |     0.007 |                -0.001 |
| Li_2016_tRNA                   | tRNA       | 18192 | rfam         |  0.283 | [0.27, 0.29]   |       0.005 |       0.401 |     0.342 |                 0.269 |
| Peri_2022_ribozyme             | Ribozyme   |  5210 | rfam         |  0.124 | [0.10, 0.15]   |       0.005 |       0.317 |     0.487 |                -0.142 |
| Pitt_2010_ribozyme             | Ribozyme   |   162 | mfe_fallback |  0.253 | [0.11, 0.40]   |       0.005 |       0.063 |    -0.117 |                 0.264 |
| Roberts_2023_hh_ribozyme       | Ribozyme   |  9045 | rfam         |  0.059 | [0.04, 0.08]   |       0.005 |       0.165 |     0.118 |                 0.053 |
| Roberts_2023_tw_ribozyme       | Ribozyme   | 10296 | rfam         | -0.05  | [-0.07, -0.03] |       0.005 |       0.082 |     0.162 |                -0.042 |
| Soo_2021_ribozyme              | Ribozyme   |  5276 | rfam         |  0.147 | [0.12, 0.17]   |       0.005 |       0.255 |     0.056 |                 0.139 |
| Tome_2014_NELFE_aptamer        | Aptamer    |  2652 | mfe_fallback |  0.199 | [0.16, 0.23]   |       0.005 |       0.123 |     0.058 |                 0.204 |
| Zhang_2024_line1_mini_ribozyme | Ribozyme   | 14431 | mfe_fallback |  0.345 | [0.33, 0.36]   |       0.005 |       0.373 |     0.194 |                 0.299 |
| Zhang_2024_line1_full_ribozyme | Ribozyme   | 23052 | mfe_fallback |  0.19  | [0.18, 0.20]   |       0.005 |       0.189 |     0.165 |                 0.166 |
| Zhang_2024_OR4K15_ribozyme     | Ribozyme   | 19556 | mfe_fallback |  0.2   | [0.19, 0.21]   |       0.005 |       0.221 |     0.177 |                 0.183 |
| McRae_2024_5tu_ribozyme        | Ribozyme   | 15942 | mfe_fallback |  0.343 | [0.33, 0.36]   |       0.005 |       0.442 |     0.478 |                 0.165 |
| McRae_2024_t1_ribozyme         | Ribozyme   | 22430 | mfe_fallback |  0.271 | [0.26, 0.28]   |       0.005 |       0.29  |     0.182 |                 0.24  |
| Kobori_2016_osa_ribozyme       | Ribozyme   | 10296 | rfam         |  0.073 | [0.06, 0.09]   |       0.005 |      -0.038 |     0.034 |                 0.07  |

S3 > best LM in 9/21 dev assays; soft_2.0 > best LM in 12/21.

Median by RNA type:

| rna_type   |    S3 |   soft_2.0 |   lm_NT |
|:-----------|------:|-----------:|--------:|
| Aptamer    | 0.199 |      0.123 |   0.058 |
| Ribozyme   | 0.124 |      0.165 |   0.162 |
| tRNA       | 0.145 |      0.368 |   0.284 |

Median by reference-structure source:

| ref_src      |    S3 |   lm_NT |   soft_2.0 |
|:-------------|------:|--------:|-----------:|
| mfe_fallback | 0.194 |   0.171 |      0.156 |
| rfam         | 0.124 |   0.162 |      0.245 |
