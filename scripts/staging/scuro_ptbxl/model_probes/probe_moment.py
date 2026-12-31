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

import torch
from momentfm import MOMENTPipeline

from common import embed_leads, parse_args, run_probe

ENCODER_LAYERS = {"small": 8, "base": 12, "large": 24}


def load_model(name, device):
    model = MOMENTPipeline.from_pretrained(
        f"AutonLab/{name}", model_kwargs={"task_name": "embedding"}
    )
    # from_pretrained leaves dropout active
    return model.eval().to(device)


def make_embed(model, sampling_rate):
    device = next(model.parameters()).device

    @torch.no_grad()
    def embed_series(series):
        # every series is one channel, embed averages over its patches
        output = model.embed(x_enc=torch.from_numpy(series[:, None]).to(device))
        return output.embeddings.cpu().numpy()

    return lambda batch: embed_leads(embed_series, batch, model.seq_len)


def main():
    args = parse_args("Probe MOMENT", list(ENCODER_LAYERS))
    name = f"MOMENT-1-{args.size}"
    info = {
        "model": name,
        "layers": f"{ENCODER_LAYERS[args.size]} encoder layers, last one used",
        "max_input_length": 512,
        "long_input": "no error up to 40000 points, but pretrained on 512; "
        "split into windows and averaged here",
        "channels": "one normalized lead at a time, embeddings concatenated; "
        "embed does not return the lead mean and std",
        "license": "MIT",
        "weights_source": f"https://huggingface.co/AutonLab/{name}",
        "pretraining_data": "Time Series Pile, "
        "https://huggingface.co/datasets/AutonLab/Timeseries-PILE",
        "seen_ptbxl_or_mimic": "neither is named in the paper, other ECG data is, "
        "https://arxiv.org/abs/2402.03885",
    }
    run_probe(
        info,
        lambda: load_model(name, args.device),
        make_embed,
        args.sample,
        args.out,
        batch_size=args.batch_size,
        device=args.device,
        num_timing=args.num_timing,
    )


if __name__ == "__main__":
    main()
