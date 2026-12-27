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

The scripts in this folder test pretrained models on the ECG signals of PTB-XL. Each probe loads one model, embeds the same records, and measures the runtime, the memory and the quality of the embeddings. The handcrafted features of Scuro are the reference.

## Models

| Model | Script | Trained on | Embedding size | License |
| --- | --- | --- | --- | --- |
| [Chronos-Bolt](https://huggingface.co/amazon/chronos-bolt-tiny) tiny, small | `probe_chronos.py` | time series | 3072, 6144 | Apache-2.0 |
| [Chronos-3](https://huggingface.co/amazon/chronos-3-tiny) tiny, small | `probe_chronos3.py` | time series | 4608, 9216 | Apache-2.0 |
| [MOMENT-1](https://huggingface.co/AutonLab/MOMENT-1-small) small, base | `probe_moment.py` | time series | 6144, 9216 | MIT |
| [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch) | `probe_timesfm.py` | time series | 15360 | Apache-2.0 |
| [Mantis V2](https://huggingface.co/paris-noah/MantisV2) | `probe_mantis.py` | synthetic time series | 6144 | Apache-2.0 |
| [ECGFounder](https://huggingface.co/PKUDigitalHealth/ECGFounder) | `probe_ecgfounder.py` | ECG | 1024 | MIT |
| [ECG-FM](https://huggingface.co/wanglab/ecg-fm) | `probe_ecgfm.py` | ECG, including PTB-XL and MIMIC-IV | 768 | MIT |

`probe_scuro.py` computes the handcrafted features. ECGFounder and ECG-FM expect 500 Hz, so 100 Hz signals are resampled for them.

The models read the signals in different ways:

| Model | Layers | Max input length | Longer input | 12 leads |
| --- | --- | --- | --- | --- |
| Chronos-Bolt tiny, small | 4, 6 | 2048 points | keeps only the last points | one at a time |
| Chronos-3 tiny, small | 4, 12 | 32768 points | keeps only the last points | together |
| MOMENT-1 small, base | 8, 12 | 512 points | no error, but trained on 512 | one at a time |
| TimesFM 2.5 | 20 | 16384 points | keeps only the last points | one at a time |
| Mantis V2 | 6 | 512 points | error if not a multiple of 32 | one at a time |
| ECGFounder | 20 | 5000 points (10 s) | no error, but trained on 10 s | together |
| ECG-FM | 12 | 2500 points (5 s) | no error, but trained on 5 s | together |

If a signal is too long, the probe splits it into windows and averages their embeddings.

## Environments

The models need different package versions. Create one environment for each row, with Python 3.10, torch 2.7.1, `psutil` and `scikit-learn`. For `scuro`, use the Scuro environment with `wfdb` installed.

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
READTHEDOCS=1 pip install ./fairseq-signals "transformers<5"
```

`READTHEDOCS=1` skips the C++ build, which we don't need for these probes.
Loading the two ECG checkpoints can run code, so only use the official files.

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

**`prepare_sample.py`** saves 1,000 records from folds 1–8 and the 2,146 labeled records of fold 9, at 100 Hz and 500 Hz. Fold 10 is not used.

**`run_all.py`** runs all probes and writes one row per model, sampling rate and device to `results.csv`. If a model fails, the row contains the error. Models without an entry in `envs.json` have the status `not_run`. Use `--only` to run single models, and a new `--out` folder for a different sample.

Each probe can also run alone. The probes for Chronos and MOMENT have a `--size` option.

## Results

Each probe trains one logistic regression model for each of the five diagnostic classes. It uses frozen embeddings from 1,000 records sampled from folds 1–8. The macro AUC is the average of the five AUC scores on fold 9.

The table shows the average time to extract an embedding for one 100 Hz recording. We measured GPU runtimes on a GTX 1660 Ti and CPU runtimes on an i5-9300H.

| Model | Macro AUC 100 Hz | Macro AUC 500 Hz | GPU ms per record | CPU ms per record |
| --- | --- | --- | --- | --- |
| Scuro handcrafted features | 0.831 | 0.834 | - | 4 |
| Chronos-Bolt tiny | 0.836 | 0.846 | 3 | 32 |
| Chronos-Bolt small | 0.851 | 0.858 | 13 | 167 |
| Chronos-3 tiny | 0.848 | 0.840 | 12 | 143 |
| Chronos-3 small | 0.856 | 0.853 | 109 | 1089 |
| MOMENT-1 small | 0.888 | 0.884 | 31 | 406 |
| MOMENT-1 base | 0.889 | 0.885 | 141 | 1516 |
| TimesFM 2.5 | 0.815 | 0.852 | 90 | 907 |
| Mantis V2 | 0.886 | 0.897 | 4 | 51 |
| ECGFounder | 0.903 | 0.905 | 3 | 24 |
| ECG-FM | 0.865 | 0.863 | 26 | 335 |

ECGFounder has the highest macro AUC at both sampling rates. Among the general-purpose models, Mantis V2 scores close to MOMENT and is much faster. Small differences of around 0.01 may be due to random variation.

ECG-FM was pretrained on data that included PTB-XL. It may score higher on fold 9 than on data from new patients.

After a run, you can find the full results, including peak GPU and CPU memory usage, in `results.csv`.
