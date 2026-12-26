# Method

## Fusion

For a candidate of class `c`, modality `m` has a report flag `a_m`, detection log-odds `x_m` and descriptors `q_m`.

```
l_m = a_m (alpha_mc x_m + beta_mc) - (1 - a_m) delta_mc        delta_mc > 0
r_m = sigmoid(phi_m(q_m, e, c))                                separate outputs for a_m = 1 and a_m = 0
z   = sum_m r_m l_m + gamma_c . u + b_c
p   = sigmoid(A z + B)
```

`e` are descriptors shared by all modalities and `u` are agreement terms such as the image overlap of two boxes.
`A` and `B` come from Platt scaling on out-of-fold predictions. The loss is the binary cross-entropy of `z` plus
`mu` times a cross-entropy that pulls `r_m` towards `1 - |sigmoid(l_m) - y|`. Because `r_m` lies in (0, 1), an
unusual descriptor can reduce the evidence of a modality but not flip its sign.

If positions are given, two additional heads predict the standard deviation along and across the viewing ray, and
the estimates are combined by covariance intersection with the reliabilities as mixture weights.

## Decision rule

With miss cost `1 + lam * risk` and false-alarm cost `K`, an object is reported if

```
logit(p) + log(1 + lam * risk) >= log K
```

`p` itself is left unchanged.

## Metrics

All rates are taken at a fixed number of false positives per frame (default 0.5).

- `mAP`: average precision of object existence, mean over classes
- `rAP`: average precision with objects weighted by their risk
- `MR`, `HRMR`: miss rate of all objects and of objects with risk >= 0.5
- `ECE`: expected calibration error
- `SR`: how often the detection state of a tracked object flips between consecutive frames

`paired_bootstrap` resamples whole recordings.
