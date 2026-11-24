# G0 tables (validation)

## Main metric (mIoU, or RMSE for BioMassters), seed mean

|                           |   anyup_multi |   anyup_multi_ctrl |   anyup_paper |   anyup_paper_ctrl |   bilinear |   bilinear_full |   guided_filter |   jbu |    naf |   rawcat_conv |   rawcat_linear |   reachability_anyup |     ua |
|:--------------------------|--------------:|-------------------:|--------------:|-------------------:|-----------:|----------------:|----------------:|------:|-------:|--------------:|----------------:|---------------------:|-------:|
| ('ai4smallfarms', 'S2')   |         35.79 |              35.79 |         35.79 |              35.79 |      35.79 |           35.79 |           35.79 | 35.79 |  35.79 |         36.4  |           35.79 |                35.85 |  35.79 |
| ('biomassters', 'S1')     |        nan    |             nan    |        nan    |             nan    |      58.04 |           58.04 |           57.64 | 56.97 | nan    |         51.92 |           56.74 |                36.9  | nan    |
| ('biomassters', 'S1+S2')  |         51.35 |             nan    |         51.43 |             nan    |      55.27 |           55.27 |           53.36 | 50.71 |  51.36 |         40.81 |           49.78 |                30.92 | nan    |
| ('biomassters', 'S2')     |         52.59 |              58.57 |         52.61 |              58.35 |      56.63 |           56.63 |           54.66 | 51.95 |  52.68 |         43.42 |           51.27 |                33.19 | nan    |
| ('hlsburnscars', 'S2')    |         71.57 |              70.53 |         71.68 |              70.47 |      71.2  |           71.21 |           71.7  | 71.87 |  71.53 |         80.13 |           71.83 |                88.91 | nan    |
| ('mados', 'S2')           |         48.01 |              41.56 |         46.87 |              42.54 |      45.39 |           44.88 |           46.06 | 47.24 |  49.69 |         69.64 |           45.58 |                59.09 |  41.88 |
| ('sen1floods11', 'S1')    |        nan    |             nan    |        nan    |             nan    |      75.42 |           75.66 |           75.98 | 76.62 | nan    |         80.69 |           76.98 |                91.12 | nan    |
| ('sen1floods11', 'S1+S2') |         82.89 |             nan    |         83.08 |             nan    |      81.77 |           81.83 |           82.4  | 82.57 |  82.77 |         90.85 |           86.05 |                95.04 |  82.77 |
| ('sen1floods11', 'S2')    |         82.2  |              79.25 |         82.54 |              79.47 |      81.11 |           81.14 |           81.76 | 81.92 |  82.21 |         91.1  |           83.84 |                92.59 |  82.11 |

## Gain over bilinear, 95% bootstrap interval

| task          | subset   | method             | metric   |   score |   bilinear |   gain |     lo |     hi | beats_bilinear   |
|:--------------|:---------|:-------------------|:---------|--------:|-----------:|-------:|-------:|-------:|:-----------------|
| ai4smallfarms | S2       | bilinear_full      | mIoU     |   35.79 |      35.79 |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | bilinear_full      | IoU_main |    0    |       0    |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | anyup_paper        | mIoU     |   35.79 |      35.79 |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | anyup_paper        | IoU_main |    0    |       0    |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | anyup_multi        | mIoU     |   35.79 |      35.79 |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | anyup_multi        | IoU_main |    0    |       0    |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | anyup_paper_ctrl   | mIoU     |   35.79 |      35.79 |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | anyup_paper_ctrl   | IoU_main |    0    |       0    |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | anyup_multi_ctrl   | mIoU     |   35.79 |      35.79 |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | anyup_multi_ctrl   | IoU_main |    0    |       0    |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | naf                | mIoU     |   35.79 |      35.79 |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | naf                | IoU_main |    0    |       0    |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | ua                 | mIoU     |   35.79 |      35.79 |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | ua                 | IoU_main |    0    |       0    |  -0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | guided_filter      | mIoU     |   35.79 |      35.79 |   0    |   0    |   0    | False            |
| ai4smallfarms | S2       | guided_filter      | IoU_main |    0    |       0    |   0    |   0    |   0    | False            |
| ai4smallfarms | S2       | jbu                | mIoU     |   35.79 |      35.79 |   0    |   0    |   0    | False            |
| ai4smallfarms | S2       | jbu                | IoU_main |    0    |       0    |   0    |   0    |   0.01 | False            |
| ai4smallfarms | S2       | rawcat_linear      | mIoU     |   35.79 |      35.79 |   0    |  -0    |   0    | False            |
| ai4smallfarms | S2       | rawcat_linear      | IoU_main |    0    |       0    |   0    |  -0    |   0.01 | False            |
| ai4smallfarms | S2       | rawcat_conv        | mIoU     |   36.4  |      35.79 |   0.59 |   0    |   1.75 | True             |
| ai4smallfarms | S2       | rawcat_conv        | IoU_main |    1.18 |       0    |   1.15 |   0    |   3.34 | True             |
| ai4smallfarms | S2       | reachability_anyup | mIoU     |   35.85 |      35.79 |   0.06 |   0    |   0.12 | False            |
| ai4smallfarms | S2       | reachability_anyup | IoU_main |    0.1  |       0    |   0.1  |   0    |   0.19 | False            |
| biomassters   | S1       | bilinear_full      | RMSE     |   58.04 |      58.04 |  -0    |  -0    |   0    | False            |
| biomassters   | S1       | guided_filter      | RMSE     |   57.64 |      58.04 |  -0.4  |  -0.44 |  -0.36 | True             |
| biomassters   | S1       | jbu                | RMSE     |   56.97 |      58.04 |  -1.07 |  -1.14 |  -1    | True             |
| biomassters   | S1       | rawcat_linear      | RMSE     |   56.74 |      58.04 |  -1.3  |  -1.39 |  -1.22 | True             |
| biomassters   | S1       | rawcat_conv        | RMSE     |   51.92 |      58.04 |  -6.12 |  -6.31 |  -5.94 | True             |
| biomassters   | S1       | reachability_anyup | RMSE     |   36.9  |      58.04 | -21.15 | -21.54 | -20.76 | True             |
| biomassters   | S1+S2    | bilinear_full      | RMSE     |   55.27 |      55.27 |  -0    |  -0    |  -0    | True             |
| biomassters   | S1+S2    | anyup_paper        | RMSE     |   51.43 |      55.27 |  -3.84 |  -4.04 |  -3.65 | True             |
| biomassters   | S1+S2    | anyup_multi        | RMSE     |   51.35 |      55.27 |  -3.91 |  -4.12 |  -3.72 | True             |
| biomassters   | S1+S2    | naf                | RMSE     |   51.36 |      55.27 |  -3.91 |  -4.08 |  -3.73 | True             |
| biomassters   | S1+S2    | guided_filter      | RMSE     |   53.36 |      55.27 |  -1.91 |  -2.03 |  -1.78 | True             |
| biomassters   | S1+S2    | jbu                | RMSE     |   50.71 |      55.27 |  -4.56 |  -4.87 |  -4.27 | True             |
| biomassters   | S1+S2    | rawcat_linear      | RMSE     |   49.78 |      55.27 |  -5.48 |  -5.74 |  -5.22 | True             |
| biomassters   | S1+S2    | rawcat_conv        | RMSE     |   40.81 |      55.27 | -14.45 | -14.87 | -14.03 | True             |
| biomassters   | S1+S2    | reachability_anyup | RMSE     |   30.92 |      55.27 | -24.34 | -24.87 | -23.79 | True             |
| biomassters   | S2       | bilinear_full      | RMSE     |   56.63 |      56.63 |   0    |  -0    |   0    | False            |
| biomassters   | S2       | anyup_paper        | RMSE     |   52.61 |      56.63 |  -4.02 |  -4.21 |  -3.83 | True             |
| biomassters   | S2       | anyup_multi        | RMSE     |   52.59 |      56.63 |  -4.03 |  -4.22 |  -3.84 | True             |
| biomassters   | S2       | anyup_paper_ctrl   | RMSE     |   58.35 |      56.63 |   1.72 |   1.63 |   1.82 | False            |
| biomassters   | S2       | anyup_multi_ctrl   | RMSE     |   58.57 |      56.63 |   1.95 |   1.84 |   2.06 | False            |
| biomassters   | S2       | naf                | RMSE     |   52.68 |      56.63 |  -3.94 |  -4.14 |  -3.76 | True             |
| biomassters   | S2       | guided_filter      | RMSE     |   54.66 |      56.63 |  -1.97 |  -2.07 |  -1.87 | True             |
| biomassters   | S2       | jbu                | RMSE     |   51.95 |      56.63 |  -4.67 |  -4.97 |  -4.4  | True             |
| biomassters   | S2       | rawcat_linear      | RMSE     |   51.27 |      56.63 |  -5.36 |  -5.64 |  -5.07 | True             |
| biomassters   | S2       | rawcat_conv        | RMSE     |   43.42 |      56.63 | -13.21 | -13.71 | -12.69 | True             |
| biomassters   | S2       | reachability_anyup | RMSE     |   33.19 |      56.63 | -23.43 | -24.17 | -22.7  | True             |
| hlsburnscars  | S2       | bilinear_full      | mIoU     |   71.21 |      71.2  |   0    |  -0.06 |   0.07 | False            |
| hlsburnscars  | S2       | bilinear_full      | IoU_main |   48.27 |      48.26 |   0.01 |  -0.11 |   0.12 | False            |
| hlsburnscars  | S2       | anyup_paper        | mIoU     |   71.68 |      71.2  |   0.48 |   0.02 |   0.93 | True             |
| hlsburnscars  | S2       | anyup_paper        | IoU_main |   49.12 |      48.26 |   0.87 |   0.04 |   1.67 | True             |
| hlsburnscars  | S2       | anyup_multi        | mIoU     |   71.57 |      71.2  |   0.38 |  -0.14 |   0.85 | False            |
| hlsburnscars  | S2       | anyup_multi        | IoU_main |   48.91 |      48.26 |   0.66 |  -0.27 |   1.5  | False            |
| hlsburnscars  | S2       | anyup_paper_ctrl   | mIoU     |   70.47 |      71.2  |  -0.77 |  -1.44 |  -0.22 | False            |
| hlsburnscars  | S2       | anyup_paper_ctrl   | IoU_main |   46.86 |      48.26 |  -1.48 |  -2.73 |  -0.48 | False            |
| hlsburnscars  | S2       | anyup_multi_ctrl   | mIoU     |   70.53 |      71.2  |  -0.72 |  -1.5  |  -0.07 | False            |
| hlsburnscars  | S2       | anyup_multi_ctrl   | IoU_main |   46.98 |      48.26 |  -1.37 |  -2.9  |  -0.22 | False            |
| hlsburnscars  | S2       | naf                | mIoU     |   71.53 |      71.2  |   0.35 |   0.05 |   0.7  | True             |
| hlsburnscars  | S2       | naf                | IoU_main |   48.89 |      48.26 |   0.67 |   0.16 |   1.3  | True             |
| hlsburnscars  | S2       | guided_filter      | mIoU     |   71.7  |      71.2  |   0.5  |   0.11 |   0.87 | True             |
| hlsburnscars  | S2       | guided_filter      | IoU_main |   49.12 |      48.26 |   0.86 |   0.17 |   1.54 | True             |
| hlsburnscars  | S2       | jbu                | mIoU     |   71.87 |      71.2  |   0.68 |   0.31 |   1.04 | True             |
| hlsburnscars  | S2       | jbu                | IoU_main |   49.5  |      48.26 |   1.27 |   0.62 |   1.91 | True             |
| hlsburnscars  | S2       | rawcat_linear      | mIoU     |   71.83 |      71.2  |   0.64 |   0.28 |   1.09 | True             |
| hlsburnscars  | S2       | rawcat_linear      | IoU_main |   49.42 |      48.26 |   1.18 |   0.54 |   2    | True             |
| hlsburnscars  | S2       | rawcat_conv        | mIoU     |   80.13 |      71.2  |   8.87 |   3.97 |  13.46 | True             |
| hlsburnscars  | S2       | rawcat_conv        | IoU_main |   64.72 |      48.26 |  16.36 |   7.86 |  24.49 | True             |
| hlsburnscars  | S2       | reachability_anyup | mIoU     |   88.91 |      71.2  |  17.72 |  14.25 |  21.11 | True             |
| hlsburnscars  | S2       | reachability_anyup | IoU_main |   80.02 |      48.26 |  31.81 |  25.4  |  38.41 | True             |
| mados         | S2       | bilinear_full      | mIoU     |   44.88 |      45.39 |  -0.53 |  -0.84 |  -0.26 | False            |
| mados         | S2       | anyup_paper        | mIoU     |   46.87 |      45.39 |   1.84 |   0.06 |   3.97 | True             |
| mados         | S2       | anyup_multi        | mIoU     |   48.01 |      45.39 |   2.58 |   0.2  |   4.96 | True             |
| mados         | S2       | anyup_paper_ctrl   | mIoU     |   42.54 |      45.39 |  -2.91 |  -4.68 |  -1.34 | False            |
| mados         | S2       | anyup_multi_ctrl   | mIoU     |   41.56 |      45.39 |  -3.92 |  -5.42 |  -2.52 | False            |
| mados         | S2       | naf                | mIoU     |   49.69 |      45.39 |   4.28 |   1.73 |   7.07 | True             |
| mados         | S2       | ua                 | mIoU     |   41.88 |      45.39 |  -3.29 |  -6.75 |   0.13 | False            |
| mados         | S2       | guided_filter      | mIoU     |   46.06 |      45.39 |   0.64 |  -0.35 |   1.73 | False            |
| mados         | S2       | jbu                | mIoU     |   47.24 |      45.39 |   1.9  |   0.21 |   3.69 | True             |
| mados         | S2       | rawcat_linear      | mIoU     |   45.58 |      45.39 |   0.21 |  -0.39 |   0.88 | False            |
| mados         | S2       | rawcat_conv        | mIoU     |   69.64 |      45.39 |  23.22 |  16.52 |  28.89 | True             |
| mados         | S2       | reachability_anyup | mIoU     |   59.09 |      45.39 |  13.71 |   9.37 |  18.1  | True             |
| sen1floods11  | S1       | bilinear_full      | mIoU     |   75.66 |      75.42 |   0.23 |   0.03 |   0.44 | True             |
| sen1floods11  | S1       | bilinear_full      | IoU_main |   56.9  |      56.45 |   0.43 |   0.07 |   0.79 | True             |
| sen1floods11  | S1       | guided_filter      | mIoU     |   75.98 |      75.42 |   0.57 |  -0.07 |   1.23 | False            |
| sen1floods11  | S1       | guided_filter      | IoU_main |   57.33 |      56.45 |   0.88 |  -0.27 |   2.06 | False            |
| sen1floods11  | S1       | jbu                | mIoU     |   76.62 |      75.42 |   1.24 |   0.44 |   2.11 | True             |
| sen1floods11  | S1       | jbu                | IoU_main |   58.51 |      56.45 |   2.12 |   0.73 |   3.66 | True             |
| sen1floods11  | S1       | rawcat_linear      | mIoU     |   76.98 |      75.42 |   1.56 |   0.93 |   2.19 | True             |
| sen1floods11  | S1       | rawcat_linear      | IoU_main |   59.2  |      56.45 |   2.74 |   1.64 |   3.81 | True             |
| sen1floods11  | S1       | rawcat_conv        | mIoU     |   80.69 |      75.42 |   5.21 |   2.23 |   8.23 | True             |
| sen1floods11  | S1       | rawcat_conv        | IoU_main |   65.95 |      56.45 |   9.39 |   4.18 |  14.7  | True             |
| sen1floods11  | S1       | reachability_anyup | mIoU     |   91.12 |      75.42 |  15.68 |  12.65 |  18.67 | True             |
| sen1floods11  | S1       | reachability_anyup | IoU_main |   84.18 |      56.45 |  27.69 |  22.69 |  32.95 | True             |
| sen1floods11  | S1+S2    | bilinear_full      | mIoU     |   81.83 |      81.77 |   0.06 |  -0.03 |   0.17 | False            |
| sen1floods11  | S1+S2    | bilinear_full      | IoU_main |   67.81 |      67.7  |   0.1  |  -0.05 |   0.3  | False            |
| sen1floods11  | S1+S2    | anyup_paper        | mIoU     |   83.08 |      81.77 |   1.34 |   0.85 |   1.89 | True             |
| sen1floods11  | S1+S2    | anyup_paper        | IoU_main |   70    |      67.7  |   2.35 |   1.47 |   3.37 | True             |
| sen1floods11  | S1+S2    | anyup_multi        | mIoU     |   82.89 |      81.77 |   1.13 |   0.79 |   1.53 | True             |
| sen1floods11  | S1+S2    | anyup_multi        | IoU_main |   69.65 |      67.7  |   1.98 |   1.36 |   2.71 | True             |
| sen1floods11  | S1+S2    | naf                | mIoU     |   82.77 |      81.77 |   1.03 |   0.57 |   1.52 | True             |
| sen1floods11  | S1+S2    | naf                | IoU_main |   69.46 |      67.7  |   1.81 |   0.98 |   2.7  | True             |
| sen1floods11  | S1+S2    | ua                 | mIoU     |   82.77 |      81.77 |   0.99 |   0.11 |   1.92 | True             |
| sen1floods11  | S1+S2    | ua                 | IoU_main |   69.48 |      67.7  |   1.76 |   0.2  |   3.43 | True             |
| sen1floods11  | S1+S2    | guided_filter      | mIoU     |   82.4  |      81.77 |   0.64 |   0.28 |   0.92 | True             |
| sen1floods11  | S1+S2    | guided_filter      | IoU_main |   68.78 |      67.7  |   1.1  |   0.45 |   1.61 | True             |
| sen1floods11  | S1+S2    | jbu                | mIoU     |   82.57 |      81.77 |   0.82 |   0.45 |   1.21 | True             |
| sen1floods11  | S1+S2    | jbu                | IoU_main |   69.13 |      67.7  |   1.46 |   0.79 |   2.21 | True             |
| sen1floods11  | S1+S2    | rawcat_linear      | mIoU     |   86.05 |      81.77 |   4.3  |   3.43 |   5.14 | True             |
| sen1floods11  | S1+S2    | rawcat_linear      | IoU_main |   75.26 |      67.7  |   7.6  |   6.01 |   9.19 | True             |
| sen1floods11  | S1+S2    | rawcat_conv        | mIoU     |   90.85 |      81.77 |   9.09 |   6.73 |  11.56 | True             |
| sen1floods11  | S1+S2    | rawcat_conv        | IoU_main |   83.81 |      67.7  |  16.14 |  11.87 |  20.61 | True             |
| sen1floods11  | S1+S2    | reachability_anyup | mIoU     |   95.04 |      81.77 |  13.31 |  10.72 |  16.3  | True             |
| sen1floods11  | S1+S2    | reachability_anyup | IoU_main |   91.17 |      67.7  |  23.57 |  18.81 |  29.27 | True             |
| sen1floods11  | S2       | bilinear_full      | mIoU     |   81.14 |      81.11 |   0.03 |  -0.03 |   0.07 | False            |
| sen1floods11  | S2       | bilinear_full      | IoU_main |   66.58 |      66.53 |   0.05 |  -0.05 |   0.13 | False            |
| sen1floods11  | S2       | anyup_paper        | mIoU     |   82.54 |      81.11 |   1.44 |   0.99 |   2    | True             |
| sen1floods11  | S2       | anyup_paper        | IoU_main |   69.03 |      66.53 |   2.53 |   1.7  |   3.58 | True             |
| sen1floods11  | S2       | anyup_multi        | mIoU     |   82.2  |      81.11 |   1.1  |   0.74 |   1.52 | True             |
| sen1floods11  | S2       | anyup_multi        | IoU_main |   68.44 |      66.53 |   1.92 |   1.27 |   2.69 | True             |
| sen1floods11  | S2       | anyup_paper_ctrl   | mIoU     |   79.47 |      81.11 |  -1.69 |  -2.33 |  -1.13 | False            |
| sen1floods11  | S2       | anyup_paper_ctrl   | IoU_main |   63.63 |      66.53 |  -3    |  -4.2  |  -1.92 | False            |
| sen1floods11  | S2       | anyup_multi_ctrl   | mIoU     |   79.25 |      81.11 |  -1.92 |  -2.62 |  -1.26 | False            |
| sen1floods11  | S2       | anyup_multi_ctrl   | IoU_main |   63.23 |      66.53 |  -3.4  |  -4.76 |  -2.17 | False            |
| sen1floods11  | S2       | naf                | mIoU     |   82.21 |      81.11 |   1.12 |   0.77 |   1.52 | True             |
| sen1floods11  | S2       | naf                | IoU_main |   68.46 |      66.53 |   1.96 |   1.32 |   2.71 | True             |
| sen1floods11  | S2       | ua                 | mIoU     |   82.11 |      81.11 |   0.98 |   0.22 |   1.8  | True             |
| sen1floods11  | S2       | ua                 | IoU_main |   68.28 |      66.53 |   1.72 |   0.39 |   3.15 | True             |
| sen1floods11  | S2       | guided_filter      | mIoU     |   81.76 |      81.11 |   0.66 |   0.41 |   0.89 | True             |
| sen1floods11  | S2       | guided_filter      | IoU_main |   67.65 |      66.53 |   1.12 |   0.69 |   1.55 | True             |
| sen1floods11  | S2       | jbu                | mIoU     |   81.92 |      81.11 |   0.82 |   0.47 |   1.26 | True             |
| sen1floods11  | S2       | jbu                | IoU_main |   67.98 |      66.53 |   1.47 |   0.84 |   2.29 | True             |
| sen1floods11  | S2       | rawcat_linear      | mIoU     |   83.84 |      81.11 |   2.75 |   2.15 |   3.41 | True             |
| sen1floods11  | S2       | rawcat_linear      | IoU_main |   71.36 |      66.53 |   4.87 |   3.74 |   6.13 | True             |
| sen1floods11  | S2       | rawcat_conv        | mIoU     |   91.1  |      81.11 |   9.96 |   6.29 |  15.58 | True             |
| sen1floods11  | S2       | rawcat_conv        | IoU_main |   84.28 |      66.53 |  17.71 |  11.14 |  27.5  | True             |
| sen1floods11  | S2       | reachability_anyup | mIoU     |   92.59 |      81.11 |  11.63 |   9.07 |  14.54 | True             |
| sen1floods11  | S2       | reachability_anyup | IoU_main |   86.79 |      66.53 |  20.57 |  15.82 |  26.46 | True             |

## E0 random-guidance control

| task          | subset   | method      | metric   |   correct_guidance |   random_guidance |   gain |    lo |    hi |
|:--------------|:---------|:------------|:---------|-------------------:|------------------:|-------:|------:|------:|
| ai4smallfarms | S2       | anyup_paper | mIoU     |              35.79 |             35.79 |  -0    | -0    |  0    |
| ai4smallfarms | S2       | anyup_multi | mIoU     |              35.79 |             35.79 |   0    |  0    |  0    |
| biomassters   | S2       | anyup_paper | RMSE     |              52.61 |             58.35 |  -5.74 | -6.02 | -5.47 |
| biomassters   | S2       | anyup_multi | RMSE     |              52.59 |             58.57 |  -5.98 | -6.27 | -5.7  |
| hlsburnscars  | S2       | anyup_paper | mIoU     |              71.68 |             70.47 |   1.26 |  0.6  |  1.93 |
| hlsburnscars  | S2       | anyup_multi | mIoU     |              71.57 |             70.53 |   1.1  |  0.43 |  1.81 |
| mados         | S2       | anyup_paper | mIoU     |              46.87 |             42.54 |   4.75 |  2.6  |  7.18 |
| mados         | S2       | anyup_multi | mIoU     |              48.01 |             41.56 |   6.51 |  4.05 |  9.08 |
| sen1floods11  | S2       | anyup_paper | mIoU     |              82.54 |             79.47 |   3.14 |  2.19 |  4.16 |
| sen1floods11  | S2       | anyup_multi | mIoU     |              82.2  |             79.25 |   3.02 |  2.17 |  3.93 |

## G0 item 6: best baseline

| task          | subset   | metric   | best_method   |   score |
|:--------------|:---------|:---------|:--------------|--------:|
| ai4smallfarms | S2       | mIoU     | jbu           |   35.79 |
| biomassters   | S1       | RMSE     | rawcat_linear |   56.74 |
| biomassters   | S1+S2    | RMSE     | rawcat_linear |   49.78 |
| biomassters   | S2       | RMSE     | rawcat_linear |   51.27 |
| hlsburnscars  | S2       | mIoU     | jbu           |   71.87 |
| mados         | S2       | mIoU     | naf           |   49.69 |
| sen1floods11  | S1       | mIoU     | rawcat_linear |   76.98 |
| sen1floods11  | S1+S2    | mIoU     | rawcat_linear |   86.05 |
| sen1floods11  | S2       | mIoU     | rawcat_linear |   83.84 |
