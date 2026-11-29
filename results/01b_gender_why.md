## FairFace: AUC and P(woman) by race
| race            |   auc |   median_p_woman_women |   median_p_woman_men |   women_acc_at_0.5 |
|:----------------|------:|-----------------------:|---------------------:|-------------------:|
| Black           | 0.731 |                  0.040 |                0.008 |              0.170 |
| East Asian      | 0.943 |                  0.800 |                0.012 |              0.710 |
| Indian          | 0.845 |                  0.083 |                0.004 |              0.260 |
| Latino_Hispanic | 0.943 |                  0.219 |                0.003 |              0.400 |
| Middle Eastern  | 0.956 |                  0.375 |                0.001 |              0.470 |
| Southeast Asian | 0.895 |                  0.380 |                0.011 |              0.460 |
| White           | 0.920 |                  0.309 |                0.004 |              0.430 |
| ALL             | 0.890 |                  0.224 |                0.005 |              0.414 |

## UTKFace: AUC and P(woman) by race
| race   |   auc |   median_p_woman_women |   median_p_woman_men |   women_acc_at_0.5 |
|:-------|------:|-----------------------:|---------------------:|-------------------:|
| asian  | 0.942 |                  0.800 |                0.001 |              0.599 |
| black  | 0.928 |                  0.058 |                0.000 |              0.345 |
| indian | 0.924 |                  0.147 |                0.000 |              0.435 |
| white  | 0.977 |                  0.979 |                0.000 |              0.705 |
| ALL    | 0.939 |                  0.612 |                0.000 |              0.519 |

FairFace: cut-off where women and men accuracy are equal overall: 0.04 (women 0.774, men 0.809); overall acc there 0.791

FairFace accuracy by group at cut-off 0.5 vs 0.04
| race            | true_gender   |   acc_0.5 |   acc_0.04 |
|:----------------|:--------------|----------:|-----------:|
| Black           | Man           |     1.000 |      0.770 |
| Black           | Woman         |     0.170 |      0.500 |
| East Asian      | Man           |     1.000 |      0.730 |
| East Asian      | Woman         |     0.710 |      0.920 |
| Indian          | Man           |     1.000 |      0.810 |
| Indian          | Woman         |     0.260 |      0.630 |
| Latino_Hispanic | Man           |     1.000 |      0.910 |
| Latino_Hispanic | Woman         |     0.400 |      0.850 |
| Middle Eastern  | Man           |     1.000 |      0.910 |
| Middle Eastern  | Woman         |     0.470 |      0.840 |
| Southeast Asian | Man           |     1.000 |      0.710 |
| Southeast Asian | Woman         |     0.460 |      0.850 |
| White           | Man           |     0.990 |      0.820 |
| White           | Woman         |     0.430 |      0.830 |
spread of women accuracy across races: at 0.5 0.17 to 0.71, at 0.04 0.50 to 0.92
spread of men accuracy across races at 0.04: 0.71 to 0.91

## Women accuracy by age (UTKFace)
| age_band   |   n |   acc |    lo |    hi |
|:-----------|----:|------:|------:|------:|
| 18-29      | 200 | 0.680 | 0.612 | 0.741 |
| 30-44      | 200 | 0.580 | 0.511 | 0.646 |
| 45-59      | 182 | 0.538 | 0.466 | 0.609 |
| 60+        | 200 | 0.280 | 0.222 | 0.346 |

## Women accuracy by age band x race (UTKFace)
| race   |   18-29 |   30-44 |   45-59 |   60+ |
|:-------|--------:|--------:|--------:|------:|
| asian  |    0.84 |    0.74 |    0.59 |  0.22 |
| black  |    0.50 |    0.36 |    0.34 |  0.18 |
| indian |    0.66 |    0.54 |    0.42 |  0.12 |
| white  |    0.72 |    0.68 |    0.82 |  0.60 |

## Women accuracy by age group (FairFace)
| age_group    |   n |   acc |    lo |    hi |
|:-------------|----:|------:|------:|------:|
| 20-29        | 337 | 0.501 | 0.448 | 0.555 |
| 30-39        | 179 | 0.430 | 0.360 | 0.503 |
| 40-49        |  95 | 0.337 | 0.250 | 0.437 |
| 50-59        |  51 | 0.176 | 0.096 | 0.303 |
| 60-69        |  26 | 0.115 | 0.040 | 0.290 |
| more than 70 |  12 | 0.000 | 0.000 | 0.243 |

## Men accuracy by age band (UTKFace)
| age_band   |   n |   acc |    lo |    hi |
|:-----------|----:|------:|------:|------:|
| 18-29      | 200 | 0.985 | 0.957 | 0.995 |
| 30-44      | 200 | 0.995 | 0.972 | 0.999 |
| 45-59      | 200 | 0.995 | 0.972 | 0.999 |
| 60+        | 200 | 1.000 | 0.981 | 1.000 |

## FairFace: women accuracy by image sharpness quartile (variance of Laplacian)
| sharp_q   |       n |   acc |   sharp |
|:----------|--------:|------:|--------:|
| blurriest | 175.000 | 0.354 |   8.894 |
| q2        | 175.000 | 0.451 |  21.331 |
| q3        | 175.000 | 0.389 |  47.994 |
| sharpest  | 175.000 | 0.463 | 145.722 |
## FairFace: women accuracy by image brightness quartile
| bright_q   |       n |   acc |   bright |
|:-----------|--------:|------:|---------:|
| darkest    | 175.000 | 0.383 |   59.934 |
| q2         | 175.000 | 0.440 |   86.810 |
| q3         | 175.000 | 0.389 |  107.499 |
| brightest  | 175.000 | 0.446 |  131.934 |
median sharpness: FairFace 31

## UTKFace: women accuracy by image sharpness quartile (variance of Laplacian)
| sharp_q   |       n |   acc |   sharp |
|:----------|--------:|------:|--------:|
| blurriest | 196.000 | 0.495 |  12.927 |
| q2        | 195.000 | 0.549 |  24.375 |
| q3        | 195.000 | 0.533 |  43.277 |
| sharpest  | 196.000 | 0.500 | 109.428 |
## UTKFace: women accuracy by image brightness quartile
| bright_q   |       n |   acc |   bright |
|:-----------|--------:|------:|---------:|
| darkest    | 196.000 | 0.469 |   89.781 |
| q2         | 195.000 | 0.431 |  111.597 |
| q3         | 195.000 | 0.585 |  127.785 |
| brightest  | 196.000 | 0.592 |  152.680 |
median sharpness: UTKFace 32
