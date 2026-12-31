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

# PTB-XL for Scuro

[PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) contains 21,799 ECG recordings from 18,869 patients.
Each recording is 10 seconds long, has 12 leads, and is available at 100 Hz and 500 Hz.
The scripts in this folder load the signals into Scuro, prepare the diagnostic labels,
read the official folds, and check the loaded data.

## Download

The dataset is 1.7 GB (3.0 GB unzipped). Keep it outside the repository.

```bash
mkdir -p ~/data && cd ~/data
curl -L -O https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip
unzip -q ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip
mv ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 ptb-xl
```

## Folder Layout

```text
scripts/staging/scuro_ptbxl/
├── load_ptbxl.py       # example for loading ECG signals into Scuro
├── ptbxl_index.py      # record paths, labels, folds and subsets
├── sanity_check.py     # checks the loaded signals against the downloaded data
└── model_probes/       # compares pretrained models on PTB-XL

ptb-xl/
├── ptbxl_database.csv  # one row per ECG, with patient ID, SCP codes, fold and record paths
├── scp_statements.csv  # SCP code definitions and diagnostic classes
├── records100/         # 100 Hz records, e.g. 00000/00001_lr.hea and 00000/00001_lr.dat
└── records500/         # 500 Hz records, e.g. 00000/00001_hr.hea and 00000/00001_hr.dat
```

## Running the Scripts

Use your Scuro environment with `wfdb` installed (`pip install wfdb`).
From the SystemDS repository root, run:

```bash
cd src/main/python
PYTHONPATH=. python ../../../scripts/staging/scuro_ptbxl/load_ptbxl.py --root ~/data/ptb-xl
PYTHONPATH=. python ../../../scripts/staging/scuro_ptbxl/ptbxl_index.py --root ~/data/ptb-xl
PYTHONPATH=. python ../../../scripts/staging/scuro_ptbxl/sanity_check.py --root ~/data/ptb-xl
```

**`load_ptbxl.py`** uses `TimeseriesLoader` with `file_format="wfdb"` to load 100 Hz and 500 Hz
recordings into `UnimodalModality` objects. It also shows how to load lead II with `channel_index=1`
and prints the signal shape for each example. By default, it loads the first 100 records.
Use `--num` to change this.

**`ptbxl_index.py`** provides `load_ptbxl_index(root, sampling_rate, num_instances, seed)`.
For each record, it returns the path relative to `root`, the labels for the five diagnostic
superclasses (NORM, MI, STTC, CD, HYP), the official `strat_fold`, and the patient ID.
A record can have more than one label. The index skips the 411 records without a diagnostic
superclass, like the PTB-XL benchmark, leaving 21,388 labeled records.

PTB-XL recommends folds 1–8 for training, fold 9 for validation, and fold 10 for testing.
Subsets keep roughly the same fold proportions as the full labeled dataset.
With the same `seed`, the 100-record subset is part of the 1,000-record subset, and so on.
The script prints the split and label counts for subsets of 100, 1,000, 5,000 and 10,000
records, and for the full labeled dataset.

**`sanity_check.py`** checks all 21,799 records at both sampling rates. It compares the
number of loaded signals and metadata entries with the number of rows in `ptbxl_database.csv`.
It also checks the loader statistics.

Each signal must contain finite `float32` values and have shape `(1000, 12)` at 100 Hz
or `(5000, 12)` at 500 Hz. The script also compares up to five records at each rate
with `wfdb.rdsamp`. The full check took about two minutes on a laptop.
Use `--num` to check only the first few records.

## Citation

PTB-XL is available under the CC BY 4.0 license. When using the dataset, please follow the
citation instructions on [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/).
