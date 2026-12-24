<!--
{% comment %}
Licensed to the Apache Software Foundation (ASF) under one or more
contributor license agreements.  See the NOTICE file distributed with
this work for additional information regarding copyright ownership.
The ASF licenses this file to you under the Apache License, Version 2.0
(the "License"); you may not use this file except in compliance with
the License.  You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
{% end comment %}
-->

# Model Probes

The scripts in this folder test pretrained models on the ECG signals of PTB-XL.
Each probe loads one model, embeds the same records, and measures the runtime, the memory
and the quality of the embeddings. The handcrafted features of Scuro are the reference.

## Models

| Model | Script | Trained on | License |
| --- | --- | --- | --- |
| [Chronos-Bolt](https://huggingface.co/amazon/chronos-bolt-tiny) tiny, small | `probe_chronos.py` | time series | Apache-2.0 |
| [Chronos-3](https://huggingface.co/amazon/chronos-3-tiny) tiny | `probe_chronos3.py` | time series | Apache-2.0 |
| [MOMENT-1](https://huggingface.co/AutonLab/MOMENT-1-small) small | `probe_moment.py` | time series | MIT |
| [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch) | `probe_timesfm.py` | time series | Apache-2.0 |
| [Mantis V2](https://huggingface.co/paris-noah/MantisV2) | `probe_mantis.py` | synthetic time series | Apache-2.0 |
| [ECGFounder](https://huggingface.co/PKUDigitalHealth/ECGFounder) | `probe_ecgfounder.py` | ECG | MIT |
| [ECG-FM](https://huggingface.co/wanglab/ecg-fm) | `probe_ecgfm.py` | ECG, including PTB-XL and MIMIC-IV | MIT |

`probe_scuro.py` computes the handcrafted features. Moirai is not included, because its
weights are only for non-commercial use.

## Environments

The models need different package versions. Create one environment for each row,
with Python 3.10, torch 2.7.1, `psutil` and `scikit-learn`. For `scuro`, use your Scuro
environment with `wfdb` installed.

| Environment | Install |
| --- | --- |
| `chronos` | `pip install chronos-forecasting==3.0.0` |
| `moment` | `pip install momentfm==0.1.4` |
| `timesfm` | `pip install timesfm==3.0.2` |
| `mantis` | `pip install mantis-tsfm==1.1.0` |
| `ecg` | ECGFounder and ECG-FM, see below |

```bash
git clone https://github.com/PKUDigitalHealth/ECGFounder && git -C ECGFounder checkout 04edac7
git clone https://github.com/Jwoo5/fairseq-signals && git -C fairseq-signals checkout 6ffdec7
mkdir fairseq-signals/fairseq_signals/examples
READTHEDOCS=1 pip install ./fairseq-signals "transformers<5"
```

`READTHEDOCS=1` skips a C++ build that is not needed here, and the `mkdir` avoids a symlink
error on Windows. Loading the two ECG checkpoints can run code, so only use the official files.

## Running the Scripts

Save the Python path of each environment in `envs.json`:

```json
{
  "scuro": "/path/to/envs/scuro/bin/python",
  "chronos": "/path/to/envs/chronos/bin/python"
}
```

From the SystemDS repository root, run in the Scuro environment:

```bash
export PYTHONPATH=$PWD/src/main/python:/path/to/ECGFounder
cd scripts/staging/scuro_ptbxl/model_probes
python prepare_sample.py --root ~/data/ptb-xl --out ~/data/ptb-xl-probes
python run_all.py --sample ~/data/ptb-xl-probes --out ~/data/ptb-xl-probes/results \
    --envs envs.json --device cuda
```

**`prepare_sample.py`** saves 1,000 records from folds 1–8 and the 2,146 labeled records of
fold 9, at 100 Hz and 500 Hz. Fold 10 is not used.

**`run_all.py`** runs all probes and writes one row per model, sampling rate and device to
`results.csv`. If a model fails, the row contains the error. Models without an entry in
`envs.json` are skipped. Use `--only` to run single models.

Each probe can also run alone. The probes for Chronos and MOMENT have a `--size` option.

## Results

The macro AUC comes from a logistic regression on the frozen embeddings, trained on folds 1–8
and scored on fold 9. All values are for 100 Hz / 500 Hz, and the runtime is per record.
They were measured on a laptop with a GTX 1660 Ti (6 GB) and an i5-9300H.

| Model | Macro AUC | HYP AUC | GPU ms | CPU ms | GPU MB |
| --- | --- | --- | --- | --- | --- |
| Scuro handcrafted features | 0.831 / 0.834 | 0.854 / 0.849 | - | 4.1 / 11.1 | - |
| Chronos-Bolt tiny | 0.836 / 0.846 | 0.742 / 0.751 | 2.9 / 19.5 | 31.9 / 218.3 | 339 / 642 |
| Chronos-Bolt small | 0.851 / 0.858 | 0.769 / 0.772 | 13.4 / 100.9 | 167.2 / 944.0 | 776 / 1373 |
| Chronos-3 tiny | 0.848 / 0.840 | 0.773 / 0.761 | 12.1 / 66.9 | 143.5 / 767.0 | 311 / 1071 |
| MOMENT-1 small | 0.888 / 0.884 | 0.791 / 0.810 | 31.1 / 215.4 | 405.8 / 1981.9 | 768 / 768 |
| TimesFM 2.5 | 0.815 / 0.852 | 0.699 / 0.754 | 90.0 / 519.2 | 907.4 / 4766.1 | 1433 / 3559 |
| Mantis V2 | 0.886 / 0.897 | 0.859 / 0.869 | 3.6 / 20.6 | 51.1 / 255.6 | 812 / 812 |
| ECGFounder | 0.903 / 0.905 | 0.844 / 0.856 | 3.0 / 3.1 | 24.1 / 23.4 | 236 / 242 |
| ECG-FM | 0.865 / 0.863 | 0.777 / 0.782 | 26.5 / 32.8 | 335.3 / 327.4 | 733 / 733 |

ECGFounder has the best score and is also fast. Mantis V2 is the best choice of the general
models. Its score is close to MOMENT, but it is about 8 times faster. Differences below 0.01
are not meaningful, because fold 9 is too small for that.

Chronos-Bolt, MOMENT, TimesFM and ECG-FM normalize each lead, so the amplitude is lost.
Their HYP AUC is lower than with the handcrafted features. ECG-FM was also pretrained on
PTB-XL, so its score can be too high.
