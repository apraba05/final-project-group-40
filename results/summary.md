# Router results

FINAL run: test sets scored.

- Embeddings: sentence-transformers/all-MiniLM-L6-v2. Its cost uses the `router_embedding` price in config/prices.yaml (a different model) as a stand-in.
- MiniLM reads at most 256 tokens; longer inputs (about 8% of MMLU) are cut off, which can drop their answer options from the embedding.
- GPU cost and latency use per-dataset median latencies; per-query times are not available.
- Router overhead is timed once and then read from results/overhead_saved.csv, so GPU-time costs repeat exactly; delete that file to time again.
- Split seeds 0-4 reshuffle train and val only; the main test set stays fixed.
- The 2x price ratio equals the real prices.
- `passes` needs 90% of large accuracy, cost <= 0.60 and accuracy above random's 95% interval; `passes_vs_mean` only asks to beat random's mean.
- The classifier counts as negligible only when its median predict time is under 1 ms (`classifier_negligible` in the overhead table). Unpriced time is not free.
- Break-even is blank unless the point passes; blank `break_even_ms` means no router passes under GPU cost.
- Cascade areas are measured against pre-router random and oracle, so they mostly show the price of calling the small model every time; read them next to AUROC.
- CPU time has no price: for non-embedding feature sets the router overhead is reported in ms and adds nothing to price-based costs (the gpu cost model counts it).
- A threshold picked on val sits at the accuracy limit, so pass/fail can flip on new data.

## Splits (n and small-model accuracy)

| dataset | split | size | mean |
|---|---|---|---|
| commonsense_qa | xdomain_test | 1221 | 0.658 |
| gsm8k | test | 300 | 0.843 |
| gsm8k | train | 900 | 0.842 |
| gsm8k | val | 300 | 0.840 |
| mmlu | test | 300 | 0.597 |
| mmlu | train | 900 | 0.597 |
| mmlu | val | 300 | 0.600 |

## Baselines at real prices

| split | baseline | accuracy | cost |
|---|---|---|---|
| val | always_small | 0.720 | 0.514 |
| val | always_large | 0.815 | 1.000 |
| val | oracle | 0.863 | 0.586 |
| test | always_small | 0.720 | 0.519 |
| test | always_large | 0.827 | 1.000 |
| test | oracle | 0.878 | 0.599 |
| xdomain_test | always_small | 0.658 | 0.494 |
| xdomain_test | always_large | 0.814 | 1.000 |
| xdomain_test | oracle | 0.870 | 0.602 |

## Validation ablation at real prices (gross and net)

| feature_set | model | auroc | brier | mode | accuracy | cost | share_small | area | gain_over_random | above_random_interval | passes_vs_mean | passes | cost_net | area_net | passes_net |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | logreg | 0.707 | 0.192 | pre-router | 0.735 | 0.588 | 0.885 | 0.002 | 0.000 | False | True | False | 0.588 | 0.002 | False |
| text | tree | 0.711 | 0.178 | pre-router | 0.757 | 0.717 | 0.557 | -0.007 | -0.003 | False | False | False | 0.717 | -0.007 | False |
| text_no_dataset | logreg | 0.640 | 0.196 | pre-router | 0.735 | 0.629 | 0.800 | 0.015 | -0.008 | False | False | False | 0.629 | 0.015 | False |
| text_no_dataset | tree | 0.643 | 0.192 | pre-router | 0.737 | 0.579 | 0.883 | 0.031 | 0.004 | False | True | False | 0.579 | 0.031 | False |
| embeddings | logreg | 0.686 | 0.182 | pre-router | 0.735 | 0.582 | 0.848 | 0.026 | 0.002 | False | True | False | 0.594 | -0.001 | False |
| embeddings | tree | 0.646 | 0.188 | pre-router | 0.735 | 0.540 | 0.937 | -0.013 | 0.010 | True | True | True | 0.553 | -0.040 | False |
| text+embeddings | logreg | 0.690 | 0.182 | pre-router | 0.735 | 0.586 | 0.855 | 0.009 | 0.001 | False | True | False | 0.598 | -0.018 | False |
| text+embeddings | tree | 0.689 | 0.180 | pre-router | 0.757 | 0.715 | 0.500 | 0.036 | -0.003 | False | False | False | 0.727 | 0.009 | False |
| confidence | logreg | 0.755 | 0.171 | cascade | 0.735 | 0.607 | 0.898 | -0.085 | -0.003 | False | False | False | 0.607 | -0.085 | False |
| confidence | tree | 0.760 | 0.171 | cascade | 0.737 | 0.643 | 0.885 | -0.143 | -0.009 | False | False | False | 0.643 | -0.143 | False |
| all | logreg | 0.734 | 0.170 | cascade | 0.735 | 0.598 | 0.915 | -0.180 | -0.001 | False | False | False | 0.610 | -0.195 | False |
| all | tree | 0.754 | 0.168 | cascade | 0.747 | 0.647 | 0.835 | -0.069 | 0.001 | False | False | False | 0.659 | -0.089 | False |

## Main routers: every cost model, gross and net

| feature_set | model | mode | cost_model | split | kind | accuracy | cost | share_small | gain_over_random | above_random_interval | passes_vs_mean | passes | break_even_cost | break_even_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text+embeddings | tree | pre-router | real | val | gross | 0.757 | 0.715 | 0.500 | -0.003 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | real | val | net | 0.757 | 0.727 | 0.500 | -0.005 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | real | test | gross | 0.777 | 0.713 | 0.500 | 0.014 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | real | test | net | 0.777 | 0.726 | 0.500 | 0.011 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | real | xdomain_test | gross | 0.658 | 0.494 | 1.000 | 0.000 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | real | xdomain_test | net | 0.658 | 0.506 | 1.000 | -0.004 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 2x | val | gross | 0.757 | 0.715 | 0.500 | -0.003 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 2x | val | net | 0.757 | 0.727 | 0.500 | -0.005 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 2x | test | gross | 0.777 | 0.713 | 0.500 | 0.014 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 2x | test | net | 0.777 | 0.726 | 0.500 | 0.011 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 2x | xdomain_test | gross | 0.658 | 0.494 | 1.000 | 0.000 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 2x | xdomain_test | net | 0.658 | 0.506 | 1.000 | -0.004 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 5x | val | gross | 0.757 | 0.529 | 0.500 | -0.002 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 5x | val | net | 0.757 | 0.534 | 0.500 | -0.003 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 5x | test | gross | 0.777 | 0.522 | 0.500 | 0.014 | False | True | False | nan | nan |
| text+embeddings | tree | pre-router | 5x | test | net | 0.777 | 0.527 | 0.500 | 0.014 | False | True | False | nan | nan |
| text+embeddings | tree | pre-router | 5x | xdomain_test | gross | 0.658 | 0.197 | 1.000 | 0.000 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 5x | xdomain_test | net | 0.658 | 0.202 | 1.000 | -0.001 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 10x | val | gross | 0.757 | 0.467 | 0.500 | -0.002 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 10x | val | net | 0.757 | 0.469 | 0.500 | -0.002 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 10x | test | gross | 0.777 | 0.458 | 0.500 | 0.014 | False | True | False | nan | nan |
| text+embeddings | tree | pre-router | 10x | test | net | 0.777 | 0.461 | 0.500 | 0.014 | False | True | False | nan | nan |
| text+embeddings | tree | pre-router | 10x | xdomain_test | gross | 0.658 | 0.099 | 1.000 | 0.000 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | 10x | xdomain_test | net | 0.658 | 0.101 | 1.000 | -0.000 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | gpu | val | gross | 0.757 | 0.820 | 0.500 | 0.028 | True | False | False | nan | nan |
| text+embeddings | tree | pre-router | gpu | val | net | 0.757 | 0.828 | 0.500 | 0.024 | True | False | False | nan | nan |
| text+embeddings | tree | pre-router | gpu | test | gross | 0.777 | 0.820 | 0.500 | 0.047 | True | False | False | nan | nan |
| text+embeddings | tree | pre-router | gpu | test | net | 0.777 | 0.828 | 0.500 | 0.043 | True | False | False | nan | nan |
| text+embeddings | tree | pre-router | gpu | xdomain_test | gross | 0.658 | 0.518 | 1.000 | 0.000 | False | False | False | nan | nan |
| text+embeddings | tree | pre-router | gpu | xdomain_test | net | 0.658 | 0.617 | 1.000 | -0.032 | False | False | False | nan | nan |
| all | tree | cascade | real | val | gross | 0.747 | 0.647 | 0.835 | 0.001 | False | False | False | nan | nan |
| all | tree | cascade | real | val | net | 0.747 | 0.659 | 0.835 | -0.002 | False | False | False | nan | nan |
| all | tree | cascade | real | test | gross | 0.747 | 0.650 | 0.833 | -0.002 | False | False | False | nan | nan |
| all | tree | cascade | real | test | net | 0.747 | 0.662 | 0.833 | -0.005 | False | False | False | nan | nan |
| all | tree | cascade | real | xdomain_test | gross | 0.723 | 0.765 | 0.730 | -0.019 | False | False | False | nan | nan |
| all | tree | cascade | real | xdomain_test | net | 0.723 | 0.777 | 0.730 | -0.022 | False | False | False | nan | nan |
| all | tree | cascade | 2x | val | gross | 0.747 | 0.647 | 0.835 | 0.001 | False | False | False | nan | nan |
| all | tree | cascade | 2x | val | net | 0.747 | 0.659 | 0.835 | -0.002 | False | False | False | nan | nan |
| all | tree | cascade | 2x | test | gross | 0.747 | 0.650 | 0.833 | -0.002 | False | False | False | nan | nan |
| all | tree | cascade | 2x | test | net | 0.747 | 0.662 | 0.833 | -0.005 | False | False | False | nan | nan |
| all | tree | cascade | 2x | xdomain_test | gross | 0.723 | 0.765 | 0.730 | -0.019 | False | False | False | nan | nan |
| all | tree | cascade | 2x | xdomain_test | net | 0.723 | 0.777 | 0.730 | -0.022 | False | False | False | nan | nan |
| all | tree | cascade | 5x | val | gross | 0.747 | 0.338 | 0.835 | 0.011 | False | True | False | nan | nan |
| all | tree | cascade | 5x | val | net | 0.747 | 0.343 | 0.835 | 0.010 | False | True | False | nan | nan |
| all | tree | cascade | 5x | test | gross | 0.747 | 0.339 | 0.833 | 0.009 | False | True | False | nan | nan |
| all | tree | cascade | 5x | test | net | 0.747 | 0.344 | 0.833 | 0.008 | False | True | False | nan | nan |
| all | tree | cascade | 5x | xdomain_test | gross | 0.723 | 0.468 | 0.730 | 0.012 | False | False | False | nan | nan |
| all | tree | cascade | 5x | xdomain_test | net | 0.723 | 0.473 | 0.730 | 0.011 | False | False | False | nan | nan |
| all | tree | cascade | 10x | val | gross | 0.747 | 0.236 | 0.835 | 0.013 | False | True | False | nan | nan |
| all | tree | cascade | 10x | val | net | 0.747 | 0.238 | 0.835 | 0.012 | False | True | False | nan | nan |
| all | tree | cascade | 10x | test | gross | 0.747 | 0.235 | 0.833 | 0.011 | False | True | False | nan | nan |
| all | tree | cascade | 10x | test | net | 0.747 | 0.237 | 0.833 | 0.011 | False | True | False | nan | nan |
| all | tree | cascade | 10x | xdomain_test | gross | 0.723 | 0.370 | 0.730 | 0.018 | True | False | False | nan | nan |
| all | tree | cascade | 10x | xdomain_test | net | 0.723 | 0.372 | 0.730 | 0.018 | True | False | False | nan | nan |
| all | tree | cascade | gpu | val | gross | 0.747 | 0.839 | 0.835 | 0.009 | False | False | False | nan | nan |
| all | tree | cascade | gpu | val | net | 0.747 | 0.847 | 0.835 | 0.005 | False | False | False | nan | nan |
| all | tree | cascade | gpu | test | gross | 0.747 | 0.830 | 0.833 | 0.012 | False | False | False | nan | nan |
| all | tree | cascade | gpu | test | net | 0.747 | 0.838 | 0.833 | 0.007 | False | False | False | nan | nan |
| all | tree | cascade | gpu | xdomain_test | gross | 0.723 | 0.789 | 0.730 | -0.023 | False | False | False | nan | nan |
| all | tree | cascade | gpu | xdomain_test | net | 0.723 | 0.887 | 0.730 | -0.054 | False | False | False | nan | nan |

## Router overhead on CPU, batch size 1 (ms)

| feature_set | model | median_features_ms | median_embedding_ms | median_predict_ms | median_total_ms | p95_total_ms | classifier_negligible |
|---|---|---|---|---|---|---|---|
| text | logreg | 0.141 | 0.000 | 0.740 | 0.879 | 1.191 | True |
| text | tree | 0.088 | 0.000 | 0.205 | 0.292 | 0.467 | True |
| text_no_dataset | logreg | 0.049 | 0.000 | 0.424 | 0.481 | 0.769 | True |
| text_no_dataset | tree | 0.049 | 0.000 | 0.164 | 0.215 | 0.370 | True |
| embeddings | logreg | 0.029 | 12.995 | 0.406 | 13.352 | 36.437 | True |
| embeddings | tree | 0.027 | 12.995 | 0.161 | 13.144 | 36.253 | True |
| text+embeddings | logreg | 0.082 | 12.995 | 0.394 | 13.539 | 36.678 | True |
| text+embeddings | tree | 0.082 | 12.995 | 0.157 | 13.284 | 36.377 | True |
| confidence | logreg | 0.029 | 0.000 | 0.381 | 0.412 | 0.674 | True |
| confidence | tree | 0.029 | 0.000 | 0.152 | 0.182 | 0.302 | True |
| all | logreg | 0.087 | 12.995 | 0.389 | 13.467 | 36.710 | True |
| all | tree | 0.089 | 12.995 | 0.153 | 13.204 | 36.416 | True |

## Expected end-to-end latency (ms per question)

| mode | feature_set | model | split | router_overhead_ms | end_to_end_ms | always_large_ms |
|---|---|---|---|---|---|---|
| pre-router | text+embeddings | tree | val | 13.284 | 1319.377 | 1593.475 |
| pre-router | text+embeddings | tree | test | 13.284 | 1319.377 | 1593.475 |
| pre-router | text+embeddings | tree | xdomain_test | 13.284 | 82.747 | 134.005 |
| cascade | all | tree | val | 13.204 | 1349.882 | 1593.475 |
| cascade | all | tree | test | 13.204 | 1335.726 | 1593.475 |
| cascade | all | tree | xdomain_test | 13.204 | 118.884 | 134.005 |

## Mean and std over split seeds 0-4 (real prices, gross)

| feature_set | model | mode | split | auroc_mean | auroc_std | accuracy_mean | accuracy_std | cost_mean | cost_std | share_small_mean | share_small_std | area_mean | area_std | gain_over_random_mean | gain_over_random_std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | logreg | pre-router | val | 0.702 | 0.007 | 0.735 | 0.009 | 0.594 | 0.045 | 0.859 | 0.084 | 0.039 | 0.029 | -0.001 | 0.001 |
| text | logreg | pre-router | test | 0.707 | 0.001 | 0.735 | 0.011 | 0.599 | 0.046 | 0.852 | 0.091 | 0.080 | 0.009 | -0.003 | 0.005 |
| text | logreg | pre-router | xdomain_test | 0.472 | 0.000 | 0.658 | 0.000 | 0.494 | 0.000 | 1.000 | 0.000 | -0.048 | 0.000 | 0.000 | 0.000 |
| text | tree | pre-router | val | 0.686 | 0.014 | 0.736 | 0.011 | 0.615 | 0.056 | 0.829 | 0.097 | 0.028 | 0.026 | -0.003 | 0.002 |
| text | tree | pre-router | test | 0.708 | 0.010 | 0.743 | 0.013 | 0.609 | 0.051 | 0.843 | 0.088 | 0.074 | 0.010 | 0.003 | 0.003 |
| text | tree | pre-router | xdomain_test | 0.500 | 0.002 | 0.660 | 0.002 | 0.500 | 0.006 | 0.990 | 0.010 | -0.005 | 0.006 | -0.001 | 0.000 |
| text_no_dataset | logreg | pre-router | val | 0.600 | 0.004 | 0.735 | 0.009 | 0.597 | 0.046 | 0.853 | 0.084 | 0.033 | 0.044 | -0.001 | 0.002 |
| text_no_dataset | logreg | pre-router | test | 0.605 | 0.005 | 0.738 | 0.011 | 0.599 | 0.043 | 0.853 | 0.083 | -0.007 | 0.012 | 0.000 | 0.002 |
| text_no_dataset | logreg | pre-router | xdomain_test | 0.487 | 0.010 | 0.660 | 0.001 | 0.497 | 0.002 | 0.995 | 0.004 | -0.023 | 0.016 | 0.000 | 0.001 |
| text_no_dataset | tree | pre-router | val | 0.630 | 0.011 | 0.748 | 0.023 | 0.618 | 0.084 | 0.772 | 0.221 | 0.044 | 0.035 | 0.008 | 0.006 |
| text_no_dataset | tree | pre-router | test | 0.628 | 0.031 | 0.742 | 0.024 | 0.622 | 0.084 | 0.765 | 0.223 | 0.023 | 0.035 | -0.001 | 0.007 |
| text_no_dataset | tree | pre-router | xdomain_test | 0.499 | 0.002 | 0.720 | 0.085 | 0.695 | 0.276 | 0.601 | 0.546 | -0.003 | 0.002 | -0.000 | 0.000 |
| embeddings | logreg | pre-router | val | 0.687 | 0.014 | 0.735 | 0.009 | 0.586 | 0.049 | 0.841 | 0.123 | 0.060 | 0.033 | 0.001 | 0.004 |
| embeddings | logreg | pre-router | test | 0.674 | 0.005 | 0.741 | 0.017 | 0.591 | 0.049 | 0.838 | 0.119 | 0.054 | 0.012 | 0.005 | 0.006 |
| embeddings | logreg | pre-router | xdomain_test | 0.499 | 0.004 | 0.694 | 0.030 | 0.593 | 0.094 | 0.801 | 0.186 | 0.064 | 0.013 | 0.005 | 0.004 |
| embeddings | tree | pre-router | val | 0.635 | 0.015 | 0.750 | 0.025 | 0.644 | 0.112 | 0.705 | 0.258 | 0.024 | 0.015 | 0.004 | 0.007 |
| embeddings | tree | pre-router | test | 0.619 | 0.010 | 0.752 | 0.028 | 0.642 | 0.111 | 0.713 | 0.262 | 0.045 | 0.022 | 0.005 | 0.005 |
| embeddings | tree | pre-router | xdomain_test | 0.506 | 0.011 | 0.722 | 0.067 | 0.693 | 0.206 | 0.603 | 0.411 | 0.007 | 0.023 | 0.002 | 0.006 |
| text+embeddings | logreg | pre-router | val | 0.694 | 0.011 | 0.735 | 0.009 | 0.586 | 0.042 | 0.852 | 0.099 | 0.054 | 0.033 | 0.001 | 0.002 |
| text+embeddings | logreg | pre-router | test | 0.686 | 0.005 | 0.737 | 0.011 | 0.589 | 0.042 | 0.854 | 0.092 | 0.063 | 0.015 | 0.001 | 0.004 |
| text+embeddings | logreg | pre-router | xdomain_test | 0.501 | 0.004 | 0.681 | 0.019 | 0.557 | 0.061 | 0.874 | 0.119 | 0.066 | 0.013 | 0.003 | 0.002 |
| text+embeddings | tree | pre-router | val | 0.680 | 0.007 | 0.737 | 0.011 | 0.584 | 0.048 | 0.878 | 0.087 | 0.065 | 0.037 | 0.004 | 0.009 |
| text+embeddings | tree | pre-router | test | 0.684 | 0.014 | 0.736 | 0.011 | 0.582 | 0.044 | 0.882 | 0.079 | 0.059 | 0.018 | 0.002 | 0.003 |
| text+embeddings | tree | pre-router | xdomain_test | 0.501 | 0.010 | 0.658 | 0.000 | 0.494 | 0.000 | 1.000 | 0.000 | 0.014 | 0.019 | 0.000 | 0.000 |
| confidence | logreg | cascade | val | 0.743 | 0.016 | 0.735 | 0.009 | 0.570 | 0.032 | 0.949 | 0.030 | -0.000 | 0.069 | 0.004 | 0.003 |
| confidence | logreg | cascade | test | 0.734 | 0.005 | 0.727 | 0.002 | 0.554 | 0.018 | 0.963 | 0.019 | -0.104 | 0.011 | -0.001 | 0.002 |
| confidence | logreg | cascade | xdomain_test | 0.595 | 0.000 | 0.685 | 0.014 | 0.573 | 0.045 | 0.922 | 0.045 | -0.142 | 0.002 | 0.002 | 0.002 |
| confidence | tree | cascade | val | 0.750 | 0.008 | 0.742 | 0.014 | 0.610 | 0.058 | 0.906 | 0.058 | -0.022 | 0.027 | 0.003 | 0.004 |
| confidence | tree | cascade | test | 0.766 | 0.011 | 0.740 | 0.016 | 0.603 | 0.059 | 0.914 | 0.055 | -0.025 | 0.046 | 0.002 | 0.004 |
| confidence | tree | cascade | xdomain_test | 0.594 | 0.017 | 0.688 | 0.018 | 0.615 | 0.070 | 0.880 | 0.070 | -0.189 | 0.029 | -0.007 | 0.005 |
| all | logreg | cascade | val | 0.735 | 0.007 | 0.735 | 0.009 | 0.646 | 0.078 | 0.874 | 0.078 | -0.154 | 0.051 | -0.012 | 0.009 |
| all | logreg | cascade | test | 0.730 | 0.009 | 0.739 | 0.012 | 0.639 | 0.071 | 0.877 | 0.074 | -0.168 | 0.024 | -0.007 | 0.006 |
| all | logreg | cascade | xdomain_test | 0.551 | 0.010 | 0.687 | 0.018 | 0.598 | 0.077 | 0.895 | 0.078 | -0.168 | 0.006 | -0.003 | 0.009 |
| all | tree | cascade | val | 0.734 | 0.018 | 0.743 | 0.016 | 0.637 | 0.084 | 0.875 | 0.088 | -0.058 | 0.051 | -0.001 | 0.010 |
| all | tree | cascade | test | 0.746 | 0.009 | 0.744 | 0.017 | 0.629 | 0.075 | 0.883 | 0.079 | -0.071 | 0.041 | -0.000 | 0.001 |
| all | tree | cascade | xdomain_test | 0.560 | 0.015 | 0.693 | 0.035 | 0.663 | 0.173 | 0.831 | 0.172 | -0.210 | 0.042 | -0.017 | 0.021 |

## Pass or fail per model and price ratio (val)

| feature_set | model | real gross | real net | 2x gross | 2x net | 5x gross | 5x net | 10x gross | 10x net | gpu gross | gpu net |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| all | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| confidence | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| confidence | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| embeddings | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| embeddings | tree | pass | fail | pass | fail | pass | pass | pass | pass | fail | fail |
| text | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text+embeddings | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text+embeddings | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text_no_dataset | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text_no_dataset | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |

## Pass or fail per model and price ratio (test)

| feature_set | model | real gross | real net | 2x gross | 2x net | 5x gross | 5x net | 10x gross | 10x net | gpu gross | gpu net |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| all | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| confidence | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| confidence | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| embeddings | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| embeddings | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text | tree | fail | fail | fail | fail | pass | pass | pass | pass | fail | fail |
| text+embeddings | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text+embeddings | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text_no_dataset | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text_no_dataset | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |

## Pass or fail per model and price ratio (xdomain_test)

| feature_set | model | real gross | real net | 2x gross | 2x net | 5x gross | 5x net | 10x gross | 10x net | gpu gross | gpu net |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| all | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| confidence | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| confidence | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| embeddings | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| embeddings | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text+embeddings | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text+embeddings | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text_no_dataset | logreg | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |
| text_no_dataset | tree | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail |

## Cross-domain gap (real prices, gross)

| feature_set | model | gain_over_random test | gain_over_random xdomain_test | area test | area xdomain_test |
|---|---|---|---|---|---|
| all | logreg | -0.006 | 0.001 | -0.169 | -0.208 |
| all | tree | -0.002 | -0.019 | -0.044 | -0.209 |
| confidence | logreg | 0.000 | -0.006 | -0.103 | -0.142 |
| confidence | tree | -0.005 | -0.001 | -0.070 | -0.136 |
| embeddings | logreg | -0.000 | 0.004 | 0.059 | 0.005 |
| embeddings | tree | -0.000 | -0.003 | 0.019 | 0.019 |
| text | logreg | -0.003 | 0.000 | 0.071 | -0.049 |
| text | tree | 0.018 | 0.000 | 0.090 | -0.005 |
| text+embeddings | logreg | -0.002 | 0.003 | 0.053 | 0.012 |
| text+embeddings | tree | 0.014 | 0.000 | 0.089 | -0.001 |
| text_no_dataset | logreg | -0.003 | 0.000 | -0.017 | -0.036 |
| text_no_dataset | tree | -0.001 | 0.002 | 0.048 | 0.006 |
