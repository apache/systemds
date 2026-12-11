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
import ast
import os

import numpy as np
import pandas as pd

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
SUBSET_SIZES = [100, 1000, 5000, 10000, None]


def load_ptbxl_index(root, sampling_rate=100, num_instances=None, seed=42):
    """Record ids, superclass labels and the official split of PTB-XL.

    Returns the record paths relative to root, an (N, 5) 0/1 label array
    over SUPERCLASSES, the strat_fold and the patient id of every record.
    Records without a diagnostic superclass are left out, as in the PTB-XL
    benchmark. A subset of num_instances records keeps the fold proportions,
    and smaller subsets are part of larger ones.
    """
    if sampling_rate not in (100, 500):
        raise ValueError(f"PTB-XL has 100 or 500 Hz records, got {sampling_rate}")
    if num_instances is not None and num_instances < 1:
        raise ValueError(f"num_instances must be positive, got {num_instances}")

    database = pd.read_csv(os.path.join(root, "ptbxl_database.csv"), index_col="ecg_id")
    statements = pd.read_csv(os.path.join(root, "scp_statements.csv"), index_col=0)
    diagnostic_class = statements[statements["diagnostic"] == 1]["diagnostic_class"]

    labels = np.zeros((len(database), len(SUPERCLASSES)), dtype=np.int64)
    for row, codes in enumerate(database["scp_codes"].apply(ast.literal_eval)):
        for code in codes:
            if code in diagnostic_class.index:
                labels[row, SUPERCLASSES.index(diagnostic_class[code])] = 1
    labeled = labels.any(axis=1)
    database, labels = database[labeled], labels[labeled]

    column = "filename_lr" if sampling_rate == 100 else "filename_hr"
    record_ids = database[column].to_numpy()
    folds = database["strat_fold"].to_numpy()
    patient_ids = database["patient_id"].to_numpy().astype(np.int64)

    keep = np.arange(len(database))
    if num_instances is not None and num_instances < len(database):
        # spread every fold evenly over one order, so any prefix keeps the
        # fold proportions and a smaller subset is a prefix of a larger one
        rng = np.random.default_rng(seed)
        position = np.empty(len(database))
        for fold in np.unique(folds):
            members = rng.permutation(np.flatnonzero(folds == fold))
            position[members] = (np.arange(len(members)) + 0.5) / len(members)
        keep = np.sort(np.argsort(position, kind="stable")[:num_instances])
    return list(record_ids[keep]), labels[keep], folds[keep], patient_ids[keep]


def main():
    parser = argparse.ArgumentParser(description="Summarize the PTB-XL subsets")
    parser.add_argument(
        "--root", required=True, help="PTB-XL folder with ptbxl_database.csv"
    )
    args = parser.parse_args()

    root = os.path.expanduser(args.root)
    for num_instances in SUBSET_SIZES:
        record_ids, labels, folds, _ = load_ptbxl_index(
            root, num_instances=num_instances
        )
        counts = {name: int(n) for name, n in zip(SUPERCLASSES, labels.sum(axis=0))}
        print(
            f"{len(record_ids)} records: train {int((folds <= 8).sum())}, "
            f"validation {int((folds == 9).sum())}, test {int((folds == 10).sum())}, "
            f"labels {counts}"
        )


if __name__ == "__main__":
    main()
