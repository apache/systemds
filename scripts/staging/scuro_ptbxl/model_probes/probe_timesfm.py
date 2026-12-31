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
from timesfm import TimesFM_2p5_200M_torch
from timesfm.torch.util import revin, update_running_stats

from common import embed_leads, parse_args, run_probe


def load_model(name, device):
    wrapper = TimesFM_2p5_200M_torch.from_pretrained(
        f"google/{name}-pytorch", torch_compile=False
    )
    return wrapper.model.to(device)


def normalize(patches, masks):
    """Normalizes every patch by the mean and std up to it, like decode does."""
    stats = [torch.zeros(len(patches), device=patches.device)] * 3
    means, stds = [], []
    for index in range(patches.shape[1]):
        stats, _ = update_running_stats(*stats, patches[:, index], masks[:, index])
        means.append(stats[1])
        stds.append(stats[2])
    normalized = revin(patches, torch.stack(means, dim=1), torch.stack(stds, dim=1))
    return torch.where(masks, 0.0, normalized)


def make_embed(model, sampling_rate):
    device = next(model.parameters()).device

    @torch.no_grad()
    def embed_series(series):
        # filled up to full patches at the front, the filled points are masked
        fill = -series.shape[1] % model.p
        series = np.pad(series, ((0, 0), (fill, 0)))
        patches = torch.from_numpy(series).to(device).unflatten(1, (-1, model.p))
        masks = torch.zeros_like(patches, dtype=torch.bool)
        masks[:, 0, :fill] = True

        # there is no embed function, these are the layers without the forecast heads
        patches = normalize(patches, masks)
        hidden = model.tokenizer(torch.cat([patches, masks.to(patches.dtype)], dim=-1))
        for layer in model.stacked_xf:
            hidden, _ = layer(hidden, masks[..., -1])
        return hidden.mean(dim=1).cpu().numpy()

    return lambda batch: embed_leads(embed_series, batch, model.config.context_limit)


def main():
    args = parse_args("Probe TimesFM 2.5", ["200m"])
    name = f"timesfm-2.5-{args.size}"
    source = f"https://huggingface.co/google/{name}-pytorch"
    info = {
        "model": name,
        "layers": "20 transformer layers, last one used",
        "max_input_length": 16384,
        "long_input": "forecast keeps only the last max_context points; "
        "5000 points fit, no windows needed",
        "channels": "one normalized lead at a time, embeddings concatenated; "
        "no embed function, mean of the last hidden states",
        "license": "Apache-2.0",
        "weights_source": source,
        "pretraining_data": "GiftEvalPretrain, Wikimedia Pageviews, Google Trends, "
        f"synthetic data, {source}",
        "seen_ptbxl_or_mimic": "neither is listed on the model card",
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
