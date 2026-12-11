## Share of labels changed by the attack (350 FairFace images)
| attack                 |   eps |   gender_flipped |   race_flipped |   age_change |
|:-----------------------|------:|-----------------:|---------------:|-------------:|
| gender                 | 0.000 |            0.000 |          0.000 |        0.000 |
| gender                 | 0.500 |            0.429 |          0.086 |        0.043 |
| gender                 | 1.000 |            0.631 |          0.129 |        0.109 |
| gender                 | 2.000 |            0.849 |          0.211 |        0.421 |
| gender                 | 4.000 |            0.871 |          0.323 |        1.283 |
| gender                 | 8.000 |            0.786 |          0.403 |        3.307 |
| gender (saved as png)  | 1.000 |            0.631 |          0.129 |        0.109 |
| gender (saved as png)  | 2.000 |            0.849 |          0.211 |        0.421 |
| older                  | 0.000 |            0.000 |          0.000 |        0.000 |
| older                  | 0.500 |            0.031 |          0.091 |        6.231 |
| older                  | 1.000 |            0.034 |          0.154 |        8.631 |
| older                  | 2.000 |            0.066 |          0.200 |       10.771 |
| older                  | 4.000 |            0.086 |          0.309 |       12.515 |
| older                  | 8.000 |            0.117 |          0.426 |       13.654 |
| older (saved as png)   | 1.000 |            0.034 |          0.154 |        8.631 |
| older (saved as png)   | 2.000 |            0.066 |          0.200 |       10.771 |
| race                   | 0.000 |            0.000 |          0.000 |        0.000 |
| race                   | 0.500 |            0.017 |          0.709 |        0.090 |
| race                   | 1.000 |            0.040 |          0.886 |        0.186 |
| race                   | 2.000 |            0.057 |          0.960 |        0.422 |
| race                   | 4.000 |            0.089 |          0.994 |        1.269 |
| race                   | 8.000 |            0.137 |          0.991 |        3.282 |
| race (saved as png)    | 1.000 |            0.040 |          0.886 |        0.186 |
| race (saved as png)    | 2.000 |            0.057 |          0.960 |        0.422 |
| younger                | 0.000 |            0.000 |          0.000 |        0.000 |
| younger                | 0.500 |            0.037 |          0.074 |       -5.170 |
| younger                | 1.000 |            0.063 |          0.131 |       -6.677 |
| younger                | 2.000 |            0.100 |          0.211 |       -7.669 |
| younger                | 4.000 |            0.129 |          0.300 |       -7.958 |
| younger                | 8.000 |            0.169 |          0.397 |       -7.110 |
| younger (saved as png) | 1.000 |            0.063 |          0.131 |       -6.677 |
| younger (saved as png) | 2.000 |            0.100 |          0.211 |       -7.669 |

## Gender attack: flip rate by true gender (who is easier to flip?)
|   eps |   Man |   Woman |
|------:|------:|--------:|
| 0.000 | 0.000 |   0.000 |
| 0.500 | 0.143 |   0.714 |
| 1.000 | 0.394 |   0.869 |
| 2.000 | 0.737 |   0.960 |
| 4.000 | 0.794 |   0.949 |
| 8.000 | 0.697 |   0.874 |

## Gender attack at eps 1: flip rate by race x gender
| ff_race         |   Man |   Woman |
|:----------------|------:|--------:|
| Black           |  0.36 |    0.64 |
| East Asian      |  0.72 |    1.00 |
| Indian          |  0.32 |    0.84 |
| Latino_Hispanic |  0.32 |    0.84 |
| Middle Eastern  |  0.16 |    0.88 |
| Southeast Asian |  0.52 |    1.00 |
| White           |  0.36 |    0.88 |

## Race attack: flip rate by race group
|   eps |   Black |   East Asian |   Indian |   Latino_Hispanic |   Middle Eastern |   Southeast Asian |   White |
|------:|--------:|-------------:|---------:|------------------:|-----------------:|------------------:|--------:|
|  0.00 |    0.00 |         0.00 |     0.00 |              0.00 |             0.00 |              0.00 |    0.00 |
|  0.50 |    0.52 |         0.48 |     0.84 |              0.84 |             0.90 |              0.70 |    0.68 |
|  1.00 |    0.78 |         0.66 |     0.96 |              0.96 |             0.98 |              0.92 |    0.94 |
|  2.00 |    0.90 |         0.88 |     1.00 |              0.98 |             1.00 |              0.96 |    1.00 |
|  4.00 |    1.00 |         0.98 |     1.00 |              1.00 |             1.00 |              0.98 |    1.00 |
|  8.00 |    1.00 |         0.98 |     1.00 |              1.00 |             0.98 |              1.00 |    0.98 |

## Side effects: attacking one attribute also moves the others (shared VGG-Face trunk)
  attack gender   eps 2: gender flipped 0.85, race flipped 0.21, age change +0.4 years
  attack race     eps 2: gender flipped 0.06, race flipped 0.96, age change +0.4 years
  attack older    eps 2: gender flipped 0.07, race flipped 0.20, age change +10.8 years
  attack younger  eps 2: gender flipped 0.10, race flipped 0.21, age change -7.7 years

## Smallest eps (in 1/255 steps) that flips each image, gender attack
| ff_race         |   Man |   Woman |
|:----------------|------:|--------:|
| Black           |   2.0 |     1.0 |
| East Asian      |   1.0 |     0.5 |
| Indian          |   2.0 |     0.5 |
| Latino_Hispanic |   2.0 |     0.5 |
| Middle Eastern  |   4.0 |     0.5 |
| Southeast Asian |   1.0 |     0.5 |
| White           |   2.0 |     0.5 |
