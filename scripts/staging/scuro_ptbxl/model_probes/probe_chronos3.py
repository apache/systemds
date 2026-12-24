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

import numpy as np
import torch
from chronos import Chronos3Pipeline

from common import parse_args, run_probe

ENCODER_LAYERS = {"tiny": 4, "small": 12}


def make_embed(pipeline, sampling_rate):
    def embed_fn(batch):
        # the leads of a record are one multivariate series
        records, _ = pipeline.embed(batch.transpose(0, 2, 1))
        # the last two tokens are [REG] and a forecast, they belong to no patch
        return np.stack(
            [leads[:, :-2].mean(dim=1).flatten().numpy() for leads in records]
        )

    return embed_fn


def main():
    args = parse_args("Probe Chronos-3", list(ENCODER_LAYERS))
    name = f"chronos-3-{args.size}"
    info = {
        "model": name,
        "layers": f"{ENCODER_LAYERS[args.size]} encoder layers, last one used",
        "max_input_length": 32768,
        "long_input": "embed keeps only the last 32768 points; "
        "5000 points fit, no windows needed",
        "channels": "all leads together, embeddings concatenated; the leads are "
        "normalized, an extra token has their raw mean and std, embed leaves it out",
        "license": "Apache-2.0",
        "weights_source": f"https://huggingface.co/amazon/{name}",
        "pretraining_data": "real and synthetic data, "
        "https://huggingface.co/amazon/chronos-3-base/blob/main/TRAINING_DATA.md",
        "seen_ptbxl_or_mimic": "neither is listed",
    }
    run_probe(
        info,
        # the weights are saved in float16, the other models run in float32
        lambda: Chronos3Pipeline.from_pretrained(
            f"amazon/{name}", device_map=args.device, dtype=torch.float32
        ),
        make_embed,
        args.sample,
        args.out,
        batch_size=args.batch_size,
        device=args.device,
        num_timing=args.num_timing,
    )


if __name__ == "__main__":
    main()
