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
from fairseq_signals.models import build_model_from_checkpoint
from huggingface_hub import hf_hub_download
from torch.nn.functional import interpolate

from common import parse_args, run_probe, window_starts

SAMPLING_RATE = 500
WINDOW = 2500


def load_model(device):
    path = hf_hub_download("wanglab/ecg-fm", "mimic_iv_ecg_physionet_pretrained.pt")
    return build_model_from_checkpoint(path).eval().to(device)


def preprocess(signals, sampling_rate):
    """Resamples to 500 Hz and normalizes every lead, like the authors do."""
    length = signals.shape[2] * SAMPLING_RATE // sampling_rate
    signals = interpolate(signals, size=length, mode="linear", align_corners=True)
    signals = signals - signals.mean(dim=2, keepdim=True)
    return signals / (signals.std(dim=2, keepdim=True, correction=0) + 1e-8)


def make_embed(model, sampling_rate):
    device = next(model.parameters()).device

    @torch.no_grad()
    def embed_fn(batch):
        signals = torch.from_numpy(batch).to(device).transpose(1, 2)
        signals = preprocess(signals, sampling_rate)
        windows = []
        for start in window_starts(signals.shape[2], WINDOW):
            window = signals[:, :, start : start + WINDOW]
            hidden = model.extract_features(window, padding_mask=None)["x"]
            windows.append(hidden.mean(dim=1))
        return torch.stack(windows).mean(dim=0).cpu().numpy()

    return embed_fn


def main():
    args = parse_args("Probe ECG-FM")
    info = {
        "model": "ecg-fm",
        "layers": "12 transformer layers, last one used",
        "max_input_length": WINDOW,
        "long_input": "no error, but pretrained on 5 s at 500 Hz; "
        "other rates are resampled, split into windows and averaged here",
        "channels": "all 12 leads together, every lead normalized before",
        "license": "MIT",
        "weights_source": "https://huggingface.co/wanglab/ecg-fm",
        "pretraining_data": "MIMIC-IV-ECG v1.0 and PhysioNet 2021 v1.0.3, "
        "https://github.com/bowang-lab/ECG-FM",
        "seen_ptbxl_or_mimic": "both, PTB-XL is part of PhysioNet 2021, "
        "https://arxiv.org/abs/2408.05178",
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
