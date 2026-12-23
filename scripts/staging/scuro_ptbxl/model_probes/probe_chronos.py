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
import math
import os

import numpy as np
import torch
from chronos import BaseChronosPipeline

from common import run_probe

ENCODER_LAYERS = {"tiny": 4, "small": 6}


def window_starts(length, window):
    """Start positions of evenly spaced windows that cover the whole signal."""
    if length <= window:
        return [0]
    count = math.ceil(length / window)
    return np.linspace(0, length - window, count).astype(int).tolist()


def make_embed(pipeline, sampling_rate):
    window = pipeline.model_context_length

    def embed_fn(batch):
        records, length = batch.shape[:2]
        # the model is univariate, every lead is one series
        series = torch.from_numpy(batch.transpose(0, 2, 1).reshape(-1, length))
        windows = []
        for start in window_starts(length, window):
            # the second value is the mean and std of every series
            hidden, _ = pipeline.embed(series[:, start : start + window])
            # the last token is [REG] and belongs to no patch
            windows.append(hidden[:, :-1].mean(dim=1))
        embeddings = torch.stack(windows).mean(dim=0)
        return embeddings.reshape(records, -1).numpy()

    return embed_fn


def main():
    parser = argparse.ArgumentParser(description="Probe Chronos-Bolt")
    parser.add_argument("--sample", required=True, help="folder of prepare_sample.py")
    parser.add_argument("--out", required=True, help="folder for the result rows")
    parser.add_argument("--size", choices=list(ENCODER_LAYERS), default="tiny")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--num-timing",
        type=int,
        help="only time this many records, without the quality check",
    )
    args = parser.parse_args()

    name = f"chronos-bolt-{args.size}"
    info = {
        "model": name,
        "layers": f"{ENCODER_LAYERS[args.size]} encoder layers, last one used",
        "max_input_length": 2048,
        "long_input": "no error, embed keeps only the last 2048 points; "
        "split into windows and averaged here",
        "channels": "one normalized lead at a time, embeddings concatenated; "
        "embed returns the lead mean and std separately, not used here",
        "license": "Apache-2.0",
        "weights_source": f"https://huggingface.co/amazon/{name}",
        "pretraining_data": "not published, "
        "https://huggingface.co/datasets/autogluon/chronos_datasets/discussions/4",
        "seen_ptbxl_or_mimic": "unknown",
    }
    run_probe(
        info,
        lambda: BaseChronosPipeline.from_pretrained(
            f"amazon/{name}", device_map=args.device
        ),
        make_embed,
        os.path.expanduser(args.sample),
        os.path.expanduser(args.out),
        batch_size=args.batch_size,
        device=args.device,
        num_timing=args.num_timing,
    )


if __name__ == "__main__":
    main()
