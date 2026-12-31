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
from huggingface_hub import hf_hub_download
from net1d import Net1D
from torch.nn.functional import interpolate

from common import parse_args, run_probe

LENGTH = 5000


def load_model(device):
    # sizes from ptbxl_eval.py of the authors, the checkpoint does not name them
    model = Net1D(
        in_channels=12,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        n_classes=150,
        use_bn=False,
        use_do=False,
        return_features=True,
    )
    path = hf_hub_download("PKUDigitalHealth/ECGFounder", "12_lead_ECGFounder.pth")
    # besides the weights the file has a numpy score
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval().to(device)


def preprocess(signals):
    """Resamples to 5000 points, one mean and std for all leads of a record."""
    signals = interpolate(signals, size=LENGTH, mode="linear", align_corners=True)
    signals = signals - signals.mean(dim=(1, 2), keepdim=True)
    return signals / (signals.std(dim=(1, 2), keepdim=True, correction=0) + 1e-8)


def make_embed(model, sampling_rate):
    device = next(model.parameters()).device

    @torch.no_grad()
    def embed_fn(batch):
        signals = torch.from_numpy(batch).to(device).transpose(1, 2)
        _, features = model(preprocess(signals))
        return features.cpu().numpy()

    return embed_fn


def main():
    args = parse_args("Probe ECGFounder")
    info = {
        "model": "ecgfounder",
        "layers": "20 convolution blocks in 7 stages, mean of the last stage",
        "max_input_length": LENGTH,
        "long_input": "no error, but pretrained on 10 s at 500 Hz; "
        "other rates are resampled, no windows needed",
        "channels": "all 12 leads together, normalized with one mean and std",
        "license": "MIT",
        "weights_source": "https://huggingface.co/PKUDigitalHealth/ECGFounder",
        "pretraining_data": "Harvard-Emory ECG Database with 150 diagnosis labels, "
        "https://arxiv.org/abs/2410.04133",
        "seen_ptbxl_or_mimic": "neither, the paper uses both only after pretraining",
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
