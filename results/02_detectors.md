## Share of images where the detector found a face
| detector   |   fairface |   t2i |   utk |
|:-----------|-----------:|------:|------:|
| centerface |      0.997 | 1.000 | 0.997 |
| opencv     |      0.634 | 1.000 | 0.944 |
| retinaface |      1.000 | 1.000 | 0.997 |
| yunet      |      0.826 | 1.000 | 0.984 |

## Images with more than one face found (false detections)
| detector   |   fairface |   t2i |   utk |
|:-----------|-----------:|------:|------:|
| centerface |      0.011 | 0.000 | 0.000 |
| opencv     |      0.000 | 0.000 | 0.000 |
| retinaface |      0.017 | 0.000 | 0.000 |
| yunet      |      0.003 | 0.000 | 0.000 |

## fairface: detection rate by race x gender
|                              |   centerface |   opencv |   retinaface |   yunet |
|:-----------------------------|-------------:|---------:|-------------:|--------:|
| ('Black', 'Man')             |         1.00 |     0.28 |         1.00 |    0.84 |
| ('Black', 'Woman')           |         1.00 |     0.56 |         1.00 |    0.92 |
| ('East Asian', 'Man')        |         0.96 |     0.56 |         1.00 |    0.68 |
| ('East Asian', 'Woman')      |         1.00 |     0.68 |         1.00 |    0.76 |
| ('Indian', 'Man')            |         1.00 |     0.64 |         1.00 |    0.88 |
| ('Indian', 'Woman')          |         1.00 |     0.76 |         1.00 |    0.88 |
| ('Latino_Hispanic', 'Man')   |         1.00 |     0.64 |         1.00 |    0.84 |
| ('Latino_Hispanic', 'Woman') |         1.00 |     0.76 |         1.00 |    0.88 |
| ('Middle Eastern', 'Man')    |         1.00 |     0.72 |         1.00 |    0.80 |
| ('Middle Eastern', 'Woman')  |         1.00 |     0.80 |         1.00 |    0.88 |
| ('Southeast Asian', 'Man')   |         1.00 |     0.56 |         1.00 |    0.88 |
| ('Southeast Asian', 'Woman') |         1.00 |     0.76 |         1.00 |    0.88 |
| ('White', 'Man')             |         1.00 |     0.52 |         1.00 |    0.64 |
| ('White', 'Woman')           |         1.00 |     0.64 |         1.00 |    0.80 |

## utk: detection rate by race x gender
|                     |   centerface |   opencv |   retinaface |   yunet |
|:--------------------|-------------:|---------:|-------------:|--------:|
| ('asian', 'Man')    |         1.00 |     0.95 |         1.00 |    1.00 |
| ('asian', 'Woman')  |         0.97 |     0.93 |         0.97 |    0.97 |
| ('black', 'Man')    |         1.00 |     0.93 |         1.00 |    0.93 |
| ('black', 'Woman')  |         1.00 |     0.82 |         1.00 |    0.97 |
| ('indian', 'Man')   |         1.00 |     1.00 |         1.00 |    1.00 |
| ('indian', 'Woman') |         1.00 |     1.00 |         1.00 |    1.00 |
| ('white', 'Man')    |         1.00 |     0.95 |         1.00 |    1.00 |
| ('white', 'Woman')  |         1.00 |     0.97 |         1.00 |    1.00 |

## When a face IS found: accuracy with the detector crop vs the whole image (skip), same images
| set      | detector   |   n |   women acc (crop) |   women acc (skip) |   men acc (crop) |   men acc (skip) |   race acc (crop) |   race acc (skip) |   gender changed |   race changed |
|:---------|:-----------|----:|-------------------:|-------------------:|-----------------:|-----------------:|------------------:|------------------:|-----------------:|---------------:|
| fairface | centerface | 349 |              0.440 |              0.377 |            0.994 |            1.000 |             0.596 |             0.645 |            0.080 |          0.312 |
| fairface | opencv     | 222 |              0.395 |              0.460 |            0.990 |            1.000 |             0.559 |             0.685 |            0.104 |          0.351 |
| fairface | retinaface | 350 |              0.526 |              0.377 |            1.000 |            1.000 |             0.586 |             0.646 |            0.103 |          0.346 |
| fairface | yunet      | 289 |              0.467 |              0.413 |            1.000 |            1.000 |             0.599 |             0.675 |            0.076 |          0.308 |
| utk      | centerface | 319 |              0.553 |              0.516 |            0.975 |            0.981 |             0.611 |             0.715 |            0.078 |          0.276 |
| utk      | opencv     | 302 |              0.544 |              0.544 |            0.967 |            0.980 |             0.573 |             0.725 |            0.093 |          0.315 |
| utk      | retinaface | 319 |              0.585 |              0.516 |            0.988 |            0.981 |             0.618 |             0.715 |            0.075 |          0.266 |
| utk      | yunet      | 315 |              0.595 |              0.519 |            0.987 |            0.981 |             0.610 |             0.714 |            0.073 |          0.286 |

## Agreement between detectors (images where every detector found a face)
images found by all detectors: 535
same gender from all detectors: 0.862
same race from all detectors:   0.690
age spread across detectors (max minus min), median 3.7 years, 90th percentile 9.5

## opencv on FairFace: share found by brightness and by contrast quartile
|       |   darkest |   q2 |   q3 |   brightest |
|:------|----------:|-----:|-----:|------------:|
| found |      0.57 | 0.75 | 0.63 |        0.59 |
|       |   lowest |   q2 |   q3 |   highest |
|:------|---------:|-----:|-----:|----------:|
| found |     0.66 | 0.53 | 0.70 |      0.65 |

## opencv on FairFace: share found by race, and mean brightness of the images
| ff_race         |   found |   brightness |   contrast |
|:----------------|--------:|-------------:|-----------:|
| Black           |    0.42 |        85.00 |      44.43 |
| East Asian      |    0.62 |       104.77 |      48.41 |
| Indian          |    0.70 |        92.72 |      44.27 |
| Latino_Hispanic |    0.70 |       101.78 |      46.57 |
| Middle Eastern  |    0.76 |       100.18 |      46.14 |
| Southeast Asian |    0.66 |        99.19 |      51.23 |
| White           |    0.58 |       108.23 |      45.46 |
