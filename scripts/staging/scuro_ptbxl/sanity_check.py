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
import os
import sys

import numpy as np
import pandas as pd
import wfdb

from systemds.scuro.dataloader.timeseries_loader import TimeseriesLoader

NUM_LEADS = 12
SAMPLING_RATES = {100: ("filename_lr", 1000), 500: ("filename_hr", 5000)}


def report(name, ok, detail):
    print(f"  {'OK  ' if ok else 'FAIL'} {name}: {detail}")
    return ok


def check_sampling_rate(root, database, sampling_rate, chunk_size, seed):
    column, length = SAMPLING_RATES[sampling_rate]
    records = list(database[column])
    print(f"{sampling_rate} Hz, {len(records)} records")
    rng = np.random.default_rng(seed)
    compared = records[:2] + [
        str(record)
        for record in rng.choice(records[2:], min(3, len(records[2:])), replace=False)
    ]

    loader = TimeseriesLoader(
        root,
        records,
        chunk_size=chunk_size,
        sampling_rate=sampling_rate,
        normalize=False,
        file_format="wfdb",
    )
    stats = loader.stats
    expected_stats = (len(records), length, NUM_LEADS, sampling_rate)
    found_stats = (
        stats.num_instances,
        stats.max_length,
        stats.num_signals,
        stats.sampling_rate,
    )

    num_data, num_metadata = 0, 0
    wrong_shape, not_finite, signals = [], [], {}
    for data, metadata, chunk in loader.iter_loaded_chunks():
        num_data += len(data)
        num_metadata += len(metadata)
        for record, signal in zip(chunk, data):
            if signal.shape != (length, NUM_LEADS) or signal.dtype != np.float32:
                wrong_shape.append(record)
            if not np.isfinite(signal).all():
                not_finite.append(record)
            if record in compared:
                signals[record] = signal

    mismatched = []
    for record in compared:
        expected, _ = wfdb.rdsamp(os.path.join(root, record))
        if not np.allclose(
            signals[record], expected, rtol=0, atol=1e-5, equal_nan=True
        ):
            mismatched.append(record)

    return all(
        [
            report(
                "instances",
                num_data == num_metadata == len(records),
                f"{num_data} loaded, {num_metadata} metadata, "
                f"{len(records)} in ptbxl_database.csv",
            ),
            report(
                "shapes",
                not wrong_shape,
                (
                    f"all ({length}, {NUM_LEADS}) float32"
                    if not wrong_shape
                    else f"{len(wrong_shape)} records differ, e.g. {wrong_shape[:3]}"
                ),
            ),
            report(
                "no NaNs",
                not not_finite,
                (
                    "all values finite"
                    if not not_finite
                    else f"{len(not_finite)} records, e.g. {not_finite[:3]}"
                ),
            ),
            report(
                "stats",
                found_stats == expected_stats,
                f"num_instances, max_length, num_signals, sampling_rate = "
                f"{found_stats}, expected {expected_stats}",
            ),
            report(
                "wfdb.rdsamp",
                not mismatched,
                f"{len(compared) - len(mismatched)} of {len(compared)} records "
                f"match {compared}",
            ),
        ]
    )


def main():
    parser = argparse.ArgumentParser(description="Sanity check on PTB-XL")
    parser.add_argument(
        "--root", required=True, help="PTB-XL folder with ptbxl_database.csv"
    )
    parser.add_argument(
        "--num", type=int, default=None, help="check only the first records"
    )
    parser.add_argument(
        "--chunk-size", type=int, default=1000, help="records loaded at once"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="seed for the records compared"
    )
    args = parser.parse_args()
    if args.num is not None and args.num < 1:
        parser.error("--num must be positive")

    root = os.path.expanduser(args.root)
    database = pd.read_csv(os.path.join(root, "ptbxl_database.csv"), index_col="ecg_id")
    if args.num is not None:
        database = database.head(args.num)

    passed = all(
        [
            check_sampling_rate(root, database, rate, args.chunk_size, args.seed)
            for rate in SAMPLING_RATES
        ]
    )
    print("all checks passed" if passed else "some checks failed")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
