# Phase 4.5 — Model Skill & Explanatory Power Study

**Date**: 2026-03-22
**Model**: ECMWF IFS025 (only model with historical data)
**Data**: 707 dates × 17 cities, B-contracts only

## Limitations

- Only ECMWF has historical ensemble data (707 dates from 2024-04-01)
- GFS/ICON/GEM multi-model comparison requires accumulated archive (~20+ dates)
- Premium variables (CAPE, cloud, etc.) also require archive accumulation
- Phases 4.5C, 4.5F, 4.5G are infrastructure-ready but data-blocked

## 4.5A: ECMWF Deterministic Forecast Skill

**Global** (n=12032):
- MAE: 2.24°F | RMSE: 3.11°F | Bias: -1.38°F
- Median AE: 1.68°F | P95: 6.11°F | P99: 10.20°F

### By City (sorted by MAE)

| City | N | MAE | RMSE | Bias | P95 |
|------|--:|----:|-----:|-----:|----:|
| Phoenix | 708 | 1.32 | 1.79 | -0.45 | 3.50 |
| Seattle | 707 | 1.37 | 1.77 | -0.73 | 3.65 |
| Houston | 708 | 1.40 | 1.87 | -0.16 | 3.74 |
| Austin | 708 | 1.68 | 2.28 | -0.30 | 4.42 |
| Atlanta | 708 | 1.76 | 2.47 | -0.55 | 4.92 |
| Dallas | 708 | 1.77 | 2.37 | -0.56 | 4.73 |
| Washington | 706 | 1.78 | 2.40 | -0.40 | 4.87 |
| NYC | 707 | 1.79 | 2.37 | -0.89 | 4.75 |
| Boston | 708 | 1.84 | 2.37 | -0.92 | 4.62 |
| Chicago | 708 | 1.85 | 2.49 | -0.81 | 5.03 |
| Minneapolis | 708 | 1.87 | 2.48 | -0.68 | 5.13 |
| Philadelphia | 708 | 2.04 | 2.55 | -1.09 | 4.81 |
| Denver | 708 | 2.04 | 2.76 | -1.17 | 5.10 |
| Miami | 708 | 2.09 | 2.42 | -1.96 | 4.19 |
| Los Angeles | 708 | 3.40 | 3.85 | -3.27 | 6.45 |
| Las Vegas | 708 | 3.82 | 4.17 | -3.66 | 6.48 |
| San Francisco | 708 | 6.29 | 7.45 | -5.84 | 14.06 |

## 4.5B: Geometry Explanatory Power

**Global** (n=17314 B-contracts):
- Rank IC (frac_in vs settlement): -0.0742
- Overall YES rate: 0.224
- Hit rate @0.55: 0.863 (n=1194)
- Hit rate @0.50: 0.860 (n=1698)
- EV/trade @0.55: $+0.0795
- EV/trade @0.50: $+0.0800

## 4.5E: Walk-Forward Threshold Sweep

| Threshold | N_train | HR_train | EV_train | N_test | HR_test | EV_test | PnL_test |
|:---------:|--------:|---------:|---------:|-------:|--------:|--------:|---------:|
| 0.30 | 2215 | 0.824 | $+0.0701 | 2236 | 0.824 | $+0.0499 | $+111.64 |
| 0.35 | 1862 | 0.832 | $+0.0767 | 1877 | 0.826 | $+0.0503 | $+94.44 |
| 0.40 | 1369 | 0.847 | $+0.0844 | 1488 | 0.827 | $+0.0472 | $+70.24 |
| 0.45 | 1097 | 0.856 | $+0.0939 | 1250 | 0.831 | $+0.0488 | $+60.95 |
| 0.50 | 758 | 0.876 | $+0.1114 | 940 | 0.847 | $+0.0547 | $+51.40 |
| 0.55 | 538 | 0.875 | $+0.1049 | 656 | 0.854 | $+0.0587 | $+38.48 |
| 0.60 | 398 | 0.894 | $+0.1157 | 509 | 0.859 | $+0.0642 | $+32.66 |
| 0.65 | 257 | 0.926 | $+0.1387 | 339 | 0.873 | $+0.0740 | $+25.07 |
| 0.70 | 176 | 0.915 | $+0.1121 | 247 | 0.878 | $+0.0776 | $+19.17 |

## 4.5H: Forensic Checks

- **[PASS]** mixture_formula: expected=0.600 actual=0.600
- **[PASS]** weight_normalization: sum=1.0000000000
- **[PASS]** no_member_count_contamination: mixture=0.500 (should be ~0.5, not 0.625)
- **[PASS]** edge_sign_convention: edge=0.200 (should be >0 for cheap NO)
- **[PASS]** tier2_no_standalone_veto: veto=False, reason=caution_only: (soft)frac_in_std=0.200>0.15
