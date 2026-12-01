# TTW

**Explicit Timestamp Modeling for Long-term Time Series Forecasting via Pattern and Residual Fusion**

Pattern Recognition · 2027 · Published · Volume 183, Part A, Article 114947

[Project page](https://joss0623.github.io/projects/ttw/) · [Research homepage](https://joss0623.github.io/)

[Published paper / DOI](https://doi.org/10.1016/j.patcog.2026.114947) · [Author manuscript](paper/manuscript.pdf)

[Publisher / DOI](https://doi.org/10.1016/j.patcog.2026.114947) · [BibTeX](https://joss0623.github.io/citations/ttw.bib)

This is the canonical paper repository. Earlier TSE_Net / TERNet and TTW-MLP experiments are predecessor implementations; publication metadata and resources follow the published Pattern Recognition article.

## Overview

Explicitly use timestamps to represent recurring temporal patterns, separate them from residual dynamics, and combine their forecasts.

## Research focus

- Timestamp modeling
- Pattern–residual fusion
- Long-term forecasting

## Implementation

The `code/` directory contains the available research implementation snapshot. Main entry points:

- [`code/models/TTW.py`](code/models/TTW.py)
- [`code/run.py`](code/run.py)
- [`code/data_provider/data_loader.py`](code/data_provider/data_loader.py)

Framework modules, dataset readers, and supporting experiments are kept with the model. Prepare the required datasets and pretrained language-model weights separately; these are not bundled with the code. Dataset locations and experiment defaults in the original scripts need to be set for your environment.

Install PyTorch for your hardware, then install the recorded dependencies:

```bash
cd code
pip install -r requirements.txt
```

Inspect the available training arguments before configuring your dataset:

```bash
cd code
python run.py --help
```

## Snapshot and verification

`release-manifest.json` records the SHA-256 of each released source file. This release was checked for Python syntax and obvious embedded credentials; it has not been retrained or certified to reproduce every paper table on a new machine.

## Acknowledgments and license

The implementation builds on existing forecasting research libraries. Original license notices are retained inside `code/`. Upstream sources include [Time-Series-Library](https://github.com/thuml/Time-Series-Library) and [CycleNet](https://github.com/ACAT-SCUT/CycleNet). The paper and figures retain their respective authors' rights.

## Consolidated development history

The earlier `Joss0623/TSE_Net` experiments and their complete Git history are preserved in the [legacy/tse-net branch](https://github.com/Joss0623/TTW/tree/legacy/tse-net). The `main` branch remains the published TTW implementation; merging the history does not replace its model code.
