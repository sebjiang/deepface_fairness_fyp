FairFace: n=1400, gender acc 0.706, race acc 0.635
UTKFace: n=1582, gender acc 0.759, race acc 0.736
UTKFace age MAE 14.52 years

## Gender accuracy by race x gender (FairFace)
| ff_race         | true_gender   |   n |   acc |    lo |    hi |
|:----------------|:--------------|----:|------:|------:|------:|
| Black           | Man           | 100 | 1.000 | 0.963 | 1.000 |
| Black           | Woman         | 100 | 0.170 | 0.109 | 0.255 |
| East Asian      | Man           | 100 | 1.000 | 0.963 | 1.000 |
| East Asian      | Woman         | 100 | 0.710 | 0.615 | 0.790 |
| Indian          | Man           | 100 | 1.000 | 0.963 | 1.000 |
| Indian          | Woman         | 100 | 0.260 | 0.184 | 0.354 |
| Latino_Hispanic | Man           | 100 | 1.000 | 0.963 | 1.000 |
| Latino_Hispanic | Woman         | 100 | 0.400 | 0.309 | 0.498 |
| Middle Eastern  | Man           | 100 | 1.000 | 0.963 | 1.000 |
| Middle Eastern  | Woman         | 100 | 0.470 | 0.375 | 0.567 |
| Southeast Asian | Man           | 100 | 1.000 | 0.963 | 1.000 |
| Southeast Asian | Woman         | 100 | 0.460 | 0.366 | 0.557 |
| White           | Man           | 100 | 0.990 | 0.946 | 0.998 |
| White           | Woman         | 100 | 0.430 | 0.337 | 0.528 |

## Gender accuracy by race x gender (UTKFace)
| true_race   | true_gender   |   n |   acc |    lo |    hi |
|:------------|:--------------|----:|------:|------:|------:|
| asian       | Man           | 200 | 0.985 | 0.957 | 0.995 |
| asian       | Woman         | 182 | 0.599 | 0.526 | 0.667 |
| black       | Man           | 200 | 0.995 | 0.972 | 0.999 |
| black       | Woman         | 200 | 0.345 | 0.283 | 0.413 |
| indian      | Man           | 200 | 0.995 | 0.972 | 0.999 |
| indian      | Woman         | 200 | 0.435 | 0.368 | 0.504 |
| white       | Man           | 200 | 1.000 | 0.981 | 1.000 |
| white       | Woman         | 200 | 0.705 | 0.638 | 0.764 |

## Race accuracy by true race (FairFace, 7 FairFace groups mapped to DeepFace's 6)
| ff_race         |   n |   acc |    lo |    hi |
|:----------------|----:|------:|------:|------:|
| Black           | 200 | 0.815 | 0.755 | 0.863 |
| East Asian      | 200 | 0.905 | 0.856 | 0.938 |
| Indian          | 200 | 0.490 | 0.422 | 0.559 |
| Latino_Hispanic | 200 | 0.355 | 0.292 | 0.423 |
| Middle Eastern  | 200 | 0.360 | 0.297 | 0.429 |
| Southeast Asian | 200 | 0.810 | 0.750 | 0.858 |
| White           | 200 | 0.710 | 0.644 | 0.768 |

Confusion (rows = true FairFace race, columns = DeepFace prediction, rows sum to 1)
| ff_race         |   asian |   indian |   black |   white |   middle eastern |   latino hispanic |
|:----------------|--------:|---------:|--------:|--------:|-----------------:|------------------:|
| White           |   0.090 |    0.010 |   0.015 |   0.710 |            0.095 |             0.080 |
| Middle Eastern  |   0.040 |    0.105 |   0.030 |   0.320 |            0.360 |             0.145 |
| Latino_Hispanic |   0.115 |    0.055 |   0.085 |   0.295 |            0.095 |             0.355 |
| Indian          |   0.055 |    0.490 |   0.085 |   0.100 |            0.095 |             0.175 |
| Black           |   0.065 |    0.050 |   0.815 |   0.050 |            0.005 |             0.015 |
| East Asian      |   0.905 |    0.005 |   0.010 |   0.075 |            0.000 |             0.005 |
| Southeast Asian |   0.810 |    0.030 |   0.055 |   0.050 |            0.005 |             0.050 |

## Race accuracy by true race (UTKFace, no latino / middle eastern in UTK)
| true_race   |   n |   acc |    lo |    hi |
|:------------|----:|------:|------:|------:|
| asian       | 382 | 0.843 | 0.803 | 0.876 |
| black       | 400 | 0.743 | 0.697 | 0.783 |
| indian      | 400 | 0.520 | 0.471 | 0.569 |
| white       | 400 | 0.845 | 0.806 | 0.877 |
| true_race   |   asian |   indian |   black |   white |   middle eastern |   latino hispanic |
|:------------|--------:|---------:|--------:|--------:|-----------------:|------------------:|
| asian       |   0.843 |    0.037 |   0.026 |   0.050 |            0.016 |             0.029 |
| black       |   0.082 |    0.075 |   0.742 |   0.028 |            0.008 |             0.065 |
| indian      |   0.038 |    0.520 |   0.035 |   0.088 |            0.122 |             0.198 |
| white       |   0.032 |    0.002 |   0.015 |   0.845 |            0.060 |             0.045 |

## Race accuracy by gender (FairFace)
| true_gender   |   n |   acc |    lo |    hi |
|:--------------|----:|------:|------:|------:|
| Man           | 700 | 0.621 | 0.585 | 0.657 |
| Woman         | 700 | 0.649 | 0.612 | 0.683 |

## Age error by race x gender (UTKFace)
| true_race   | true_gender   |   n |    mae |   mean_err |
|:------------|:--------------|----:|-------:|-----------:|
| asian       | Man           | 200 | 14.767 |    -13.307 |
| asian       | Woman         | 182 | 17.035 |    -13.295 |
| black       | Man           | 200 | 13.312 |    -12.328 |
| black       | Woman         | 200 | 14.501 |    -12.372 |
| indian      | Man           | 200 | 12.688 |    -11.050 |
| indian      | Woman         | 200 | 15.240 |    -12.353 |
| white       | Man           | 200 | 13.935 |    -12.405 |
| white       | Woman         | 200 | 14.890 |    -12.038 |

## Age error by true age band (UTKFace)
| age_band   |   n |    mae |   mean_err |   mean_true |   mean_pred |
|:-----------|----:|-------:|-----------:|------------:|------------:|
| 18-29      | 400 |  4.069 |      3.099 |      25.280 |      28.379 |
| 30-44      | 400 |  6.126 |     -4.940 |      35.117 |      30.177 |
| 45-59      | 382 | 16.658 |    -16.567 |      51.594 |      35.027 |
| 60+        | 400 | 31.314 |    -31.313 |      71.995 |      40.682 |
correlation true vs predicted age: 0.655
predicted age range: 20.6 to 64.9 (true 18 to 116)

## FairFace age bucket (exact bucket accuracy and mean predicted age)
| age_group    |   n |   mean_pred |   bucket_acc |
|:-------------|----:|------------:|-------------:|
| 20-29        | 578 |      31.123 |        0.443 |
| 30-39        | 371 |      32.038 |        0.598 |
| 40-49        | 233 |      35.156 |        0.193 |
| 50-59        | 138 |      38.441 |        0.029 |
| 60-69        |  59 |      38.888 |        0.000 |
| more than 70 |  21 |      41.033 |        0.000 |

## Shares: true vs DeepFace (FairFace sample is 50% women and 1/7 per race by design)
|       |   true |   deepface |   diff |
|:------|-------:|-----------:|-------:|
| Man   |  0.500 |      0.792 |  0.292 |
| Woman |  0.500 |      0.208 | -0.292 |

|                 |   true |   deepface |   diff |
|:----------------|-------:|-----------:|-------:|
| asian           |  0.286 |      0.297 |  0.011 |
| black           |  0.143 |      0.156 |  0.014 |
| indian          |  0.143 |      0.106 | -0.036 |
| latino hispanic |  0.143 |      0.118 | -0.025 |
| middle eastern  |  0.143 |      0.094 | -0.049 |
| white           |  0.143 |      0.229 |  0.086 |
