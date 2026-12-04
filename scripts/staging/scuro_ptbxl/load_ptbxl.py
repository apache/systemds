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

import pandas as pd

from systemds.scuro.dataloader.timeseries_loader import TimeseriesLoader
from systemds.scuro.modality.type import ModalityType
from systemds.scuro.modality.unimodal_modality import UnimodalModality


def load_ptbxl(root, records, sampling_rate, channel_index=None):
    loader = TimeseriesLoader(
        root,
        records,
        sampling_rate=sampling_rate,
        file_format="wfdb",
        modality_type=ModalityType.PHYSIOLOGICAL,
        channel_index=channel_index,
    )
    modality = UnimodalModality(loader)
    modality.extract_raw_data()
    return modality


def describe(name, modality):
    loader = modality.data_loader
    print(
        f"{name}: {len(modality.data)} records, shape {modality.data[0].shape}, "
        f"{loader.sampling_rate} Hz, leads {loader.signal_names}"
    )


def main():
    parser = argparse.ArgumentParser(description="Load PTB-XL into Scuro")
    parser.add_argument(
        "--root", required=True, help="PTB-XL folder with ptbxl_database.csv"
    )
    parser.add_argument(
        "--num", type=int, default=100, help="number of records to load"
    )
    args = parser.parse_args()

    root = os.path.expanduser(args.root)
    database = pd.read_csv(
        os.path.join(root, "ptbxl_database.csv"), index_col="ecg_id"
    ).head(args.num)
    records_100 = list(database["filename_lr"])
    records_500 = list(database["filename_hr"])

    describe("100 Hz", load_ptbxl(root, records_100, 100))
    describe("500 Hz", load_ptbxl(root, records_500, 500))
    describe("100 Hz, lead II", load_ptbxl(root, records_100, 100, channel_index=1))


if __name__ == "__main__":
    main()
