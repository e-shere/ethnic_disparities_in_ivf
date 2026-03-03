# Ethnic Disparities in IVF

Code repository for the paper **"Ethnic disparities in the success of in vitro fertilisation (IVF) treatment in the United Kingdom"**.

## Overview

This study investigates whether ethnic background is independently associated with IVF outcomes across two complementary datasets: national-scale HFEA registry data and a multicentre clinical cohort. Outcomes examined include egg collection numbers, fertilisation, implantation, maturation, clinical pregnancy, miscarriage, multiple pregnancy, and live birth rates. Analyses are performed with and without adjustment for confounders including age, BMI, diagnosis, and treatment protocol.

## Repository Structure

```
├── HFEA/                          # National registry analysis (R)
│
├── Multicentre Analysis/          # Multicentre cohort analysis (Python)
│   ├── fresh.py / frozen.py       # Fresh and frozen cycle descriptive tables
│   └── ethnicity_models/          # MICE imputation + regression pipelines
│
└── DRNet/                         # DRNet model implementation (Python)
```

## License

This repository is released under the [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](LICENSE.md) licence. You are free to share and adapt the material for non-commercial purposes with appropriate attribution.
