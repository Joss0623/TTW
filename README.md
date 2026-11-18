# Timestamp Modeling Experiments

This repository contains the TERNet timestamp-modeling experiments, including pattern extraction, residual forecasting, and learned forecast fusion.

## Implementation

- `models/TERNet.py`: pattern and residual modeling with learned fusion.
- `models/TERNet_DLinear.py` and `models/TERNet_TST.py`: alternative forecasting backbones.
- `models/TERNet_nopk.py`: an experimental variant.

For the maintained paper projects and publication resources, see [Simengxu Qiao’s research homepage](https://joss0623.github.io/).

## Acknowledgments

This code builds on [CycleNet](https://github.com/ACAT-SCUT/CycleNet) and its forecasting infrastructure. Please refer to the upstream repository for the CycleNet paper, official implementation, and original authors. Existing license notices are retained.
