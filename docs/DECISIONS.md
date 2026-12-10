# Implementation decisions

**Paper:** arXiv:2510.06388v2, *Truthful Calibration Errors for Multi-Class Prediction*.
**Repository:** `AdamFadel/neurips-2026-ml-intern-truthful-calibration` (private), default branch `main`.
**Approved:** E1-E10 on 2026-12-10 (Stage 5 authorisation). E11-E16 remain open.

Status labels: **[Paper]** stated in v2 at the cited page; **[Inf]** strong inference, not written in the paper; **[Assume]** chosen by the team.

## Metric library (approved, binding)

| ID | Decision | Value | Status | Source of the value |
|---|---|---|---|---|
| E1 | ConfECE definition | `(1/n) * sum_B abs(sum_{i in B}(c_i - z_i))`, built on **fixed** bins | [Inf] | Fig. 1 caption p3; p6 "usual confidence aggregation"; Fig. 3a magnitudes |
| E2 | ConfCE definition | `(1/n^2) * sum_B (sum_{i in B}(c_i - z_i))^2`, built on **quantile** bins | [Inf] | Def. 3.2 p6 first term; Fig. 3b magnitudes |
| E3 | Fixed-bin boundaries | right-closed `((j-1)/m, j/m]`, `0 in I_1`; edges `arange(1,m+1)/m` in float64; clip to `[0,1]` and count; `c = 1.0` goes to the last bin | [Assume] over a [Paper] option (p5) |
| E4 | Quantile tie order | `seeded_uniform` (primary); `stable_index` available as a sensitivity arm | [Assume]; tie order is [Unknown] in the paper |
| E5 | Quantile index arithmetic | 1-based rank `i`; `bin = (i*m - 1) // n`, i.e. `ceil(i*m/n) - 1` | [Paper] p5 `(j-1)n/m < i <= jn/m` |
| E6 | Argmax tie rule | lowest index; **one** float64 probability array yields `r`, `c`, `z` and `err` | [Assume]; the rule is [Unknown], but must be fixed (p4) |
| E7 | Precision | logits stored fp32 or better; softmax / temperature / metrics in float64; AMP off at evaluation | [Assume] |
| E8 | Empty bins | contribute `0` (empty sum); never used as a denominator | [Proof] |
| E9 | Temperature fit | 1-D convex solve in `beta = 1/T`; L-BFGS-B; Brent cross-check; convergence `|f'| < 1e-8`; report `log T`; flag bound hits | [Paper] p22 for the objective and method; settings [Assume] |
| E10 | Correct S1-1 LinECE | `(1/n) * sum_B ||sum_{i in B}(u_i - phi(y_i))||_1` - **norm of the per-bin sum** | [Paper] Def. 2.1 p5 |

## Explicitly not implemented

- **E13, the +/- uncertainty procedure.** Not approved, not guessed. `--pm` exits with a message; no `pm` column is emitted, and every results file records `pm_method: "not_implemented"`.
- **E12, the warm-up filter.** Default `none`. `drop_first_k` and `err_threshold` exist only as separately labelled sensitivity arms; no value is asserted.
- **E11, pooling.** Pooled Spearman is computed and *labelled pooled*; per-trace mean is available as a labelled secondary result. No silent choice.

## Still open (do not implement as if known)

| ID | Question |
|---|---|
| E11 | pooled vs per-trace Spearman |
| E12 | warm-up rule and the split it uses |
| E13 | +/- method and resampling unit |
| E14 | validation gates (implemented as tests; acceptance thresholds pending) |
| E15 | secondary analyses |
| E16 | success / falsification thresholds |
