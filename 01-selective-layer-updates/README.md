# Better Than Random?

*A Negative Result on Layer Selection for Test-Time Training*

[中文摘要](README.zh-CN.md) · [Methods and array definitions](METHODS.md) · [Book-level estimates](data/summary.json)

If only one of six candidate updates can be kept, can the model tell which one will help on the next 64 predictions? We trained a selector on features of the current text, activations and proposed weight changes. **On 96 held-out books, it showed no clear improvement over skipping updates or choosing a layer uniformly at random.**

## What happened over four updates?

We used In-Place TTT Qwen3-4B on PG-19. Every 1,024 tokens, each policy continued from its own attention cache and retained weights. After the first block, a gate decided whether to enable updates for the whole book. The gated random baseline used the same admission probability for each book. Once admitted, either policy committed one update at each of four steps.

![Both primary 95% intervals cross zero. In a separate comparison, updating all six layers increased mean loss.](figures/effects.png)

The plot uses [observed book-level differences](data/summary.json) and [this script](plot.py). Each row subtracts the second policy's mean negative log-likelihood (NLL) from the first. **Lower is better.** Units are 0.001 nat/token. Skipping all updates gave a mean NLL of 2.414578 nat/token.

| Comparison | Mean | Paired 95% interval | Better / tied / worse, by book |
| --- | ---: | ---: | ---: |
| Gated selector − skip all | +0.064 | [−0.145, +0.283] | 9 / 75 / 12 |
| Gated selector − gated random | +0.093 | [−0.068, +0.259] | 9 / 75 / 12 |
| Ungated selector − random | +0.186 | [−0.194, +0.557] | 44 / 0 / 52 |
| Update all six − skip all | +0.780 | [+0.166, +1.392] | 40 / 0 / 56 |

Only the first two comparisons were primary. We required both upper bounds to fall below zero, with a nonzero expected number of admitted books. Neither cleared that bar. The intervals also allow small gains. **This test does not establish equivalence.**

The 75 ties have a simple explanation. Those books had zero probability of passing the gate. Of the remaining books, 10 always passed and 11 passed with probability 0.8. Integrating over this one decision gives 18.8 expected admissions. Removing the gate still left substantial uncertainty.

## Did the update direction help?

In a separate local experiment, we held each history fixed and scored six possible writes and a skip. Adding three direction cosines changed the preferred layer in **90 of 384 windows**. The change in expected loss relative to the selector without these cosines was +0.154 [−0.081, +0.393] in the same units. These branches start on the random policy's path and stop after one window. They cannot show how a different policy would perform over four steps. [Direction ablation](data/direction.json)

## How stable were the labels?

On the **40 fitting books only**, the NVIDIA L4 and NVIDIA A100 runs used the same seeds, targets and random layer choices. They agreed on whether a write helped for **453/960** candidates and on the best layer for **29/160** windows. We counted a write as helpful if it reduced next-window NLL relative to skipping that write. [Device comparison](data/sensitivity.json)

The runs did not enforce identical projection tensors or intermediate states. These observations leave several explanations open, including projection differences and accumulated numerical drift. Before training a larger selector, we would hold the projection and pre-update state fixed and repeat the scoring.

## Reproduce the analysis

Use Python 3.10+ in this directory. The included numeric arrays let you refit the regressions and recompute the primary comparisons without network access or a GPU.

```bash
python -m pip install "numpy>=1.24"
python reproduce.py
python refit.py
python rank_check.py
python -m unittest -v
```

To rebuild the figure, install Matplotlib with `python -m pip install "matplotlib>=3.6"` and run `python plot.py`. See [the protocol](METHODS.md) for the exact split, scoring positions, gate, data schema and limitations.

The release starts at window-level measurements. It does not rerun the language model. All six candidates were computed in the original experiment, so the matched budget refers to committed updates. We did not measure deployment speed, energy or peak memory savings.
