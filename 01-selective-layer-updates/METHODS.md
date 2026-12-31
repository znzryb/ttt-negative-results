# Study 01 · Protocol and data

[Results](README.md) · [中文摘要](README.zh-CN.md) · [Checksums](data/SHA256SUMS)

## What was measured

We tested a learned layer selector on [In-Place TTT Qwen3-4B](https://huggingface.co/zhongweixie/inplace-ttt-qwen3-4b-64k-ttt/tree/db3abb638f0af403413c190401e986ebe6033580) and [PG-19](https://huggingface.co/datasets/emozilla/pg19/tree/d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4/data). The primary run used an NVIDIA A100-SXM4-40GB with PyTorch 2.14.1+cu130. Only the MLP down projections at layers 0, 6, 12, 18, 24 and 30 used 4-bit weights. Updates used rank-26 BF16 factors. Each policy retained its own full causal key/value cache and fast weights. State was reset between books.

We reused 40 books for fitting. For the next 160, we shuffled the first PG-19 training shard with seed 512119, excluding 56 previously used books and duplicates by URL or normalized title. We tokenized the first 80,000 characters without special tokens, skipped 4,096 tokens and required another 4,161. We shuffled these 160 books together with their assigned randomness using seed 728019. The first 64 calibrated the gate and the other 96 were held out for this study. The split implies no claim about model pretraining exposure.

Every 1,024 tokens, the model proposed six updates. A write replaced the factors of the chosen layer. Unselected layers kept their previous factors. Each policy continued along its own path for four steps. At step *t* (1 through 4) we scored next-token predictions at zero-based input positions `1024 × t` through `1024 × t + 63`. Targets were one position later. All policies saw the same true token sequence.

## Which layer should receive an update?

For each fitting book and each of four states on the uniform path, we evaluated seven short branches. One skipped the current update and six each wrote one layer. The target for a layer was the mean 64-token NLL after its write minus the mean after skipping it. Negative values mean the write helped. Each branch ended after scoring. Its cache and updates were discarded.

We fit a separate ridge regression per layer on 160 observations. Each feature was centered and divided by its population standard deviation, using 1 when the deviation was below 1e−10. The penalty was 32 on the sum of squared slopes. Intercepts were unpenalized. Each row below adds features to all preceding rows.

| Columns, counting from 1 | Features |
| --- | --- |
| 1–3 | Fractions of repeated unigrams and bigrams in the current block, then the zero-based step |
| 4–7 | Log RMS of normalized MLP input, gated intermediate and down-projection output, then the norm of the mean of the last 64 intermediate vectors divided by their RMS vector norm |
| 8–10 | Indicator for existing factors, log norm of the proposed low-rank weight update, log ratio of the output change norm to the output norm over the last 64 rows |
| 11–13 | Cosines of that change with the normalized input, down-projection output and prior low-rank output over those rows, using zero for an absent prior |

Each learned policy chose the lowest predicted loss difference with probability 0.8, breaking ties toward shallower layers. The remaining 0.2 went to a uniform draw over six layers. Prefix, activation and full policies used the first 3, 7 and 13 columns respectively. The 10-column fit isolates the direction features in a local diagnostic.

## When should a book receive updates?

The first block gives six predictions per projection seed. For each seed we used 0.8 times their minimum plus 0.2 times their mean, then averaged the three scores. Lower is more promising.

The reference set contains the 37 calibration books on which the ungated full policy did no better than skipping all updates, averaged across seeds and windows. For a new book, let *L* count lower reference scores, *E* count equal scores and *n* be the reference size. The probability of enabling all four writes is

```text
p = clip((0.1 × (n + 1) − L) / (1 + E), 0, 1)
```

An empty reference set closes the gate. We integrated over one gate draw per book. Both gated policies have the same probability of making four commits. Differences in layer reuse can change the final bytes retained.

The 10% target is marginal over random splits and gate draws under exchangeability of non-improving books with their randomness. In this split, the gate admitted an expected 10.6 of 48 non-improving test books (22.08%) and 8.2 of 48 improving ones (17.08%). [An exact post hoc calculation](rank_check.py) fixes the 85 non-improving books and reassigns 37 to calibration. The mean admission rate is 10%, and 4.93% of assignments reach at least the observed rate. That tail probability describes split sensitivity. It is not a test of the selector's utility.

## Statistical unit and decision rule

For each book, average within each window, then across the three projection seeds and four windows. If *d* and *u* denote the resulting full-policy and uniform differences from skipping all writes, the primary contrasts are *p d* and *p (d − u)*. A gate probability of zero gives an exact tie.

Draw 96 books with replacement 50,000 times with NumPy `default_rng(551207)`, reusing the draws for every contrast. Take the 2.5th and 97.5th percentiles of the paired means. These intervals condition on the fit and calibration. The prespecified decision required positive expected admissions and both upper limits below zero. Other comparisons are exploratory and carry no multiplicity adjustment.

## Files and units

[windows.npz](data/windows.npz) contains seven float64 arrays. Read it with `numpy.load(..., allow_pickle=False)`. Raw losses and local differences are in **nat/token**. The JSON contrasts and gate scores are scaled by 1,000. The JSON baseline `avg_off_nll` stays in nat/token.

| Array | Axes in storage order | Content |
| --- | --- | --- |
| `fit_x` | 40 × 4 × 6 × 13 | A100 fitting books, steps, layers, features |
| `fit_y`, `l4_y` | 40 × 4 × 6 | Paired single-write differences on the fitting books on A100 and L4 respectively |
| `first_x` | 3 × 160 × 6 × 13 | First-block features for each seed and new book, calibration first |
| `test_x`, `test_y` | 96 × 4 × 6 × 13 and 96 × 4 × 6 | Local features and labels along the first seed's uniform path |
| `nll` | 3 × 160 × 4 × 6 | Mean loss over 64 targets by seed, book, step and policy |

Seed order is 731291, 983171, 314159. Fitting and local comparisons use the first seed. The last axis of `nll` contains **policies** in the order skip, update all six, uniform, prefix, activation, full. Layer axes elsewhere use increasing layer index.

- [summary.json](data/summary.json) holds calibration values, gate probabilities, book-level contrasts, intervals, retained factor sizes and local diagnostics.
- [direction.json](data/direction.json) compares local predictions with and without the three cosines.
- [sensitivity.json](data/sensitivity.json) compares the two GPU runs on the fitting books. Only A100 measurements enter the main results.

[refit.py](refit.py) checks the fits, scores, measured trajectory averages and local diagnostics. [reproduce.py](reproduce.py) checks the gate and four reported comparisons. These scripts reuse measured losses. Estimating a new policy's multi-step trajectory requires new model runs, since earlier choices affect later states.
