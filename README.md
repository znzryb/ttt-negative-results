# TTT Negative Results

A collection of reproducible negative results in test-time training.

**[01 · Better Than Random?](01-selective-layer-updates/README.md)**

*A Negative Result on Layer Selection for Test-Time Training* · [中文摘要](01-selective-layer-updates/README.zh-CN.md)

If a model can update just one layer at a time, can it use signals from the text it has already read to pick a better layer than a random draw?

On **96 held-out PG-19 books**, our learned selector for **In-Place TTT Qwen3-4B** showed no clear gain over either skipping all updates or choosing a random layer with the same update opportunities. Both paired 95% intervals included zero. The result covers this selector, model and four-step protocol.

![Mean differences in next-token loss for two primary and two exploratory comparisons](01-selective-layer-updates/figures/effects.png)

[Book-level results](01-selective-layer-updates/data/summary.json) · [Protocol and data](01-selective-layer-updates/METHODS.md) · [Plot code](01-selective-layer-updates/plot.py)

## Check the result on a CPU

From the repository root, use Python 3.10+ with NumPy. The scripts work offline once the dependencies are installed.

```bash
cd 01-selective-layer-updates
python -m pip install "numpy>=1.24"
python reproduce.py
python refit.py
python -m unittest -v
```

The first script reconstructs the gate and the paired bootstrap intervals. The second fits the layer predictors again from numeric features and checks the recorded window losses. The release contains no book text, token sequences or model weights. Repeating model inference falls outside its scope.

## What to try before scaling a selector

Check whether the same proposed update keeps its estimated benefit across repeated runs. In a separate comparison of the 40 fitting books, two GPU runs agreed on whether an update helped in **453 of 960** cases. They used the same seeds and layer choices, but the numerical states could differ. [What this check can tell us](01-selective-layer-updates/README.md#how-stable-were-the-labels)

Original code and study materials are available under [Apache 2.0](LICENSE). The linked checkpoint and corpus have their own terms.
