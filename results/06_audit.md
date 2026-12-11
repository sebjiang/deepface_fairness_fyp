## Share of women DeepFace reports for sets of 100 images with a known true share
| race            |   0.0 |   0.25 |   0.5 |   0.75 |   1.0 |
|:----------------|------:|-------:|------:|-------:|------:|
| White           |  0.01 |   0.11 |  0.22 |   0.32 |  0.43 |
| Middle Eastern  |  0.00 |   0.12 |  0.24 |   0.35 |  0.47 |
| Latino_Hispanic |  0.00 |   0.10 |  0.20 |   0.30 |  0.40 |
| Indian          |  0.00 |   0.06 |  0.13 |   0.19 |  0.26 |
| Black           |  0.00 |   0.04 |  0.09 |   0.13 |  0.17 |
| East Asian      |  0.00 |   0.18 |  0.35 |   0.53 |  0.71 |
| Southeast Asian |  0.00 |   0.11 |  0.23 |   0.34 |  0.46 |

If every group really had 50% women, DeepFace would report:
  White            22% (95% of audits between 15% and 29%)
  Middle Eastern   24% (95% of audits between 17% and 30%)
  Latino_Hispanic  20% (95% of audits between 13% and 27%)
  Indian           13% (95% of audits between 7% and 19%)
  Black            9% (95% of audits between 4% and 14%)
  East Asian       35% (95% of audits between 29% and 42%)
  Southeast Asian  23% (95% of audits between 16% and 30%)
  -> apparent gap between groups: 27% points, true gap 0

## Correcting the reported share (true share 0.5), error rates from a separate calibration set
| race            |   reported |   corrected_same_data |   corrected_lo |   corrected_hi |   corrected_with_utk_rates |
|:----------------|-----------:|----------------------:|---------------:|---------------:|---------------------------:|
| White           |       0.25 |                  0.67 |           0.47 |           0.88 |                       0.35 |
| Middle Eastern  |       0.24 |                  0.52 |           0.37 |           0.67 |                     nan    |
| Latino_Hispanic |       0.20 |                  0.50 |           0.33 |           0.68 |                     nan    |
| Indian          |       0.10 |                  0.31 |           0.16 |           0.50 |                       0.22 |
| Black           |       0.08 |                  0.45 |           0.17 |           0.72 |                       0.22 |
| East Asian      |       0.36 |                  0.52 |           0.43 |           0.60 |                       0.59 |
| Southeast Asian |       0.23 |                  0.50 |           0.35 |           0.65 |                     nan    |
corrected_same_data: rates from the other half of FairFace. corrected_with_utk_rates: rates from UTKFace.
