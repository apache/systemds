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

import numpy as np

from systemds.scuro.representations.physiological_representations import (
    HRVHF,
    HRVLF,
    HRVLFHF,
    HRVVLF,
    RMSSD,
    SDNN,
    PoincareSD1,
    PoincareSD2,
    RRPerMinute,
    pNN,
)
from systemds.scuro.representations.timeseries_representations import (
    ACF,
    RMS,
    BandpowerFFT,
    Kurtosis,
    LastValue,
    Max,
    Mean,
    Min,
    ObservationDensity,
    Quantile,
    Skew,
    SpectralCentroid,
    Std,
    Sum,
    TransitionCount,
    ZeroCrossingRate,
)

from common import run_probe

STATISTICS = [
    Mean,
    Std,
    Min,
    Max,
    Sum,
    Skew,
    Kurtosis,
    Quantile,
    RMS,
    ZeroCrossingRate,
    LastValue,
    TransitionCount,
    ObservationDensity,
    ACF,
    SpectralCentroid,
    BandpowerFFT,
]
RR_FEATURES = [SDNN, RMSSD, pNN, RRPerMinute, PoincareSD1, PoincareSD2]
HRV_BANDS = [HRVVLF, HRVLF, HRVHF, HRVLFHF]
RHYTHM_LEAD = 1

INFO = {
    "model": "scuro_handcrafted",
    "layers": "16 statistics per lead, 10 heart rate features on lead II",
    "max_input_length": "none",
    "long_input": "any length",
    "channels": "per lead",
    "license": "Apache-2.0",
    "weights_source": "none, no trained weights",
    "pretraining_data": "none",
    "seen_ptbxl_or_mimic": "no",
}


def make_embed(model, sampling_rate):
    statistics = [representation() for representation in STATISTICS]
    # the heart rate features expect the ecg rate, the hrv bands call it signal_fs
    heart_rate = [feature(fs=sampling_rate) for feature in RR_FEATURES]
    heart_rate += [band(signal_fs=sampling_rate) for band in HRV_BANDS]

    def embed_fn(batch):
        leads = np.transpose(batch, (0, 2, 1))
        features = [
            np.asarray(statistic.compute_feature(leads, axis=-1))
            for statistic in statistics
        ]
        features.append(
            np.array(
                [
                    [
                        float(feature.compute_feature(record[:, RHYTHM_LEAD]))
                        for feature in heart_rate
                    ]
                    for record in batch
                ]
            )
        )
        return np.nan_to_num(
            np.concatenate(features, axis=1), nan=0.0, posinf=0.0, neginf=0.0
        )

    return embed_fn


def main():
    parser = argparse.ArgumentParser(description="Probe Scuro's handcrafted features")
    parser.add_argument("--sample", required=True, help="folder of prepare_sample.py")
    parser.add_argument("--out", required=True, help="folder for the result rows")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    run_probe(
        INFO,
        lambda: None,
        make_embed,
        os.path.expanduser(args.sample),
        os.path.expanduser(args.out),
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
