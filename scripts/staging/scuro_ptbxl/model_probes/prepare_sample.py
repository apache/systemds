# -------------------------------------------------------------
#
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
#
# -------------------------------------------------------------

import argparse
import json
import os
import sys

import numpy as np

from systemds.scuro.dataloader.timeseries_loader import TimeseriesLoader
from systemds.scuro.modality.type import ModalityType

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ptbxl_index import SUPERCLASSES, load_ptbxl_index

TRAIN_FOLDS = range(1, 9)
VALIDATION_FOLD = 9
SAMPLING_RATES = (100, 500)


def spread_subset(folds, num_instances, seed):
    """Picks num_instances positions so that every fold keeps its share."""
    if num_instances is None or num_instances >= len(folds):
        return np.arange(len(folds))
    rng = np.random.default_rng(seed)
    position = np.empty(len(folds))
    for fold in np.unique(folds):
        members = rng.permutation(np.flatnonzero(folds == fold))
        position[members] = (np.arange(len(members)) + 0.5) / len(members)
    return np.sort(np.argsort(position, kind="stable")[:num_instances])


def select_records(root, num_train, num_validation, seed):
    _, labels, folds, patient_ids = load_ptbxl_index(root)
    train = np.flatnonzero(np.isin(folds, TRAIN_FOLDS))
    train = train[spread_subset(folds[train], num_train, seed)]
    validation = np.flatnonzero(folds == VALIDATION_FOLD)
    validation = validation[spread_subset(folds[validation], num_validation, seed)]
    return {"train": train, "validation": validation}, labels, folds, patient_ids


def load_signals(root, records, sampling_rate):
    loader = TimeseriesLoader(
        root,
        records,
        sampling_rate=sampling_rate,
        normalize=False,
        file_format="wfdb",
        modality_type=ModalityType.PHYSIOLOGICAL,
    )
    data, _ = loader.load()
    return np.stack(data), loader.signal_names


def main():
    parser = argparse.ArgumentParser(
        description="Save a fixed PTB-XL sample for the model probes"
    )
    parser.add_argument(
        "--root", required=True, help="PTB-XL folder with ptbxl_database.csv"
    )
    parser.add_argument("--out", required=True, help="folder for the saved sample")
    parser.add_argument(
        "--num-train", type=int, default=1000, help="records from folds 1-8"
    )
    parser.add_argument(
        "--num-validation",
        type=int,
        default=None,
        help="records from fold 9, all of them by default",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = os.path.expanduser(args.root)
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)

    splits, labels, folds, patient_ids = select_records(
        root, args.num_train, args.num_validation, args.seed
    )
    for sampling_rate in SAMPLING_RATES:
        record_ids = np.array(load_ptbxl_index(root, sampling_rate)[0])
        arrays = {}
        for split, rows in splits.items():
            signals, signal_names = load_signals(
                root, list(record_ids[rows]), sampling_rate
            )
            arrays[f"{split}_x"] = signals
            arrays[f"{split}_y"] = labels[rows]
            arrays[f"{split}_records"] = record_ids[rows]
            arrays[f"{split}_folds"] = folds[rows]
            arrays[f"{split}_patients"] = patient_ids[rows]
            print(
                f"{sampling_rate} Hz {split}: {signals.shape} {signals.dtype}, "
                f"labels {dict(zip(SUPERCLASSES, labels[rows].sum(axis=0).tolist()))}"
            )
        np.savez(os.path.join(out, f"ptbxl_{sampling_rate}hz.npz"), **arrays)

    info = {
        "seed": args.seed,
        "num_train": len(splits["train"]),
        "num_validation": len(splits["validation"]),
        "train_folds": list(TRAIN_FOLDS),
        "validation_fold": VALIDATION_FOLD,
        "superclasses": SUPERCLASSES,
        "signal_names": signal_names,
        "normalized": False,
    }
    with open(os.path.join(out, "sample.json"), "w") as file:
        json.dump(info, file, indent=2)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
