|   condition | task          | subset   | detail                                                                                                                | pass   | vs          |
|------------:|:--------------|:---------|:----------------------------------------------------------------------------------------------------------------------|:-------|:------------|
|           1 | sen1floods11  | S1       | vs bilinear +1.72 [+1.08, +2.43] (min 1.2); vs raw-band -0.59 [-1.40, +0.02]                                          | False  | nan         |
|           1 | sen1floods11  | S2       | vs bilinear +3.49 [+1.87, +4.90] (min 1.2); vs raw-band +0.48 [-1.64, +1.87]                                          | False  | nan         |
|           1 | sen1floods11  | S1+S2    | vs bilinear +2.73 [+1.83, +3.63] (min 1.2); vs raw-band -3.04 [-7.53, -0.86]                                          | False  | nan         |
|           1 | mados         | S2       | vs bilinear +1.80 [-0.39, +3.73] (min 0.7); vs raw-band +0.35 [-2.10, +2.84]                                          | False  | nan         |
|           1 | biomassters   | S1       | vs bilinear -0.61 [-0.67, -0.55] (min 5.0); vs raw-band +0.65 [+0.62, +0.69]                                          | False  | nan         |
|           1 | biomassters   | S2       | vs bilinear -5.93 [-6.05, -5.79] (min 5.0); vs raw-band -0.57 [-0.65, -0.48]                                          | True   | nan         |
|           1 | biomassters   | S1+S2    | vs bilinear -5.58 [-5.69, -5.47] (min 5.0); vs raw-band -0.15 [-0.21, -0.08]                                          | True   | nan         |
|           2 | sen1floods11  | S1       | vs bilinear +1.72 [+1.08, +2.43]                                                                                      | True   | nan         |
|           2 | sen1floods11  | S2       | vs bilinear +3.49 [+1.87, +4.90]                                                                                      | True   | nan         |
|           2 | sen1floods11  | S1+S2    | vs bilinear +2.73 [+1.83, +3.63]                                                                                      | True   | nan         |
|           2 | ai4smallfarms | S2       | vs bilinear +0.00 [+0.00, +0.00]                                                                                      | True   | nan         |
|           2 | mados         | S2       | vs bilinear +1.80 [-0.39, +3.73]                                                                                      | True   | nan         |
|           2 | hlsburnscars  | S2       | vs bilinear -0.09 [-0.38, +0.17]                                                                                      | True   | nan         |
|           2 | biomassters   | S1       | vs bilinear -0.61 [-0.67, -0.55]                                                                                      | True   | nan         |
|           2 | biomassters   | S2       | vs bilinear -5.93 [-6.05, -5.79]                                                                                      | True   | nan         |
|           2 | biomassters   | S1+S2    | vs bilinear -5.58 [-5.69, -5.47]                                                                                      | True   | nan         |
|           3 | sen1floods11  | S2       | +2.09 [+0.79, +3.11]                                                                                                  | True   | anyup_paper |
|           3 | sen1floods11  | S2       | +2.18 [+0.82, +3.25]                                                                                                  | True   | anyup_multi |
|           3 | sen1floods11  | S2       | +2.40 [+1.14, +3.46]                                                                                                  | True   | naf         |
|           3 | sen1floods11  | S2       | +2.63 [+0.40, +4.39]                                                                                                  | True   | ua          |
|           3 | mados         | S2       | -1.34 [-3.20, +0.54]                                                                                                  | True   | anyup_paper |
|           3 | mados         | S2       | -1.21 [-3.16, +0.65]                                                                                                  | True   | anyup_multi |
|           3 | mados         | S2       | -1.37 [-3.68, +0.86]                                                                                                  | True   | naf         |
|           3 | mados         | S2       | +7.19 [+4.46, +10.21]                                                                                                 | True   | ua          |
|           3 | biomassters   | S2       | -1.87 [-1.92, -1.81]                                                                                                  | True   | anyup_paper |
|           3 | biomassters   | S2       | -1.86 [-1.92, -1.81]                                                                                                  | True   | anyup_multi |
|           3 | biomassters   | S2       | -1.91 [-1.96, -1.85]                                                                                                  | True   | naf         |
|           4 | sen1floods11  | S1+S2    | anyup_paper +1.67 [+0.96, +2.39]; anyup_multi +1.66 [+1.01, +2.36]; naf +1.68 [+0.99, +2.36]; ua +1.77 [+0.45, +3.07] | True   | nan         |
|           4 | biomassters   | S1+S2    | anyup_paper -1.66 [-1.71, -1.60]; anyup_multi -1.57 [-1.62, -1.51]; naf -1.61 [-1.66, -1.55]                          | True   | nan         |
|           5 | sen1floods11  | S1+S2    | ours+conv 88.85 vs UPerNet 88.58 (margin 2.0); ms/window 6.28 vs 1.98; peak GB 4.06 vs 0.78                           | False  | nan         |
|           5 | mados         | S2       | ours+conv 56.30 vs UPerNet 56.98 (margin 2.0); ms/window 6.28 vs 1.98; peak GB 4.02 vs 0.78                           | False  | nan         |