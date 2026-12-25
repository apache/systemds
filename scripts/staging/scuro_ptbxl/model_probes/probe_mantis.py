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
from mantis.architecture import MantisV2

from common import embed_leads, parse_args, run_probe

WINDOW = 512


def load_model(device):
    # the authors take the third layer for frozen features
    model = MantisV2(device=device, return_transf_layer=2, output_token="combined")
    return model.from_pretrained("paris-noah/MantisV2").eval()


def make_embed(model, sampling_rate):
    device = next(model.parameters()).device

    @torch.no_grad()
    def embed_series(series):
        return model(torch.from_numpy(series[:, None]).to(device)).cpu().numpy()

    return lambda batch: embed_leads(embed_series, batch, WINDOW)


def main():
    args = parse_args("Probe Mantis V2")
    info = {
        "model": "MantisV2",
        "layers": "6 transformer layers, third one used",
        "max_input_length": WINDOW,
        "long_input": "any multiple of 32 runs, always as 32 patches, pretrained on 512; "
        "split into windows and averaged here",
        "channels": "one lead at a time, embeddings concatenated; "
        "the raw mean and std of every patch are part of the input",
        "license": "Apache-2.0",
        "weights_source": "https://huggingface.co/paris-noah/MantisV2",
        "pretraining_data": "synthetic, "
        "https://huggingface.co/datasets/paris-noah/CauKer2M",
        "seen_ptbxl_or_mimic": "no",
    }
    run_probe(
        info,
        lambda: load_model(args.device),
        make_embed,
        args.sample,
        args.out,
        batch_size=args.batch_size,
        device=args.device,
        num_timing=args.num_timing,
    )


if __name__ == "__main__":
    main()
