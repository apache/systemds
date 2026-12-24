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
import json
import math
import os
import platform
import threading
import time

import numpy as np
import psutil
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
C_VALUES = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]
INFO_FIELDS = [
    "layers",
    "max_input_length",
    "long_input",
    "channels",
    "license",
    "weights_source",
    "pretraining_data",
    "seen_ptbxl_or_mimic",
]
COLUMNS = [
    "model",
    "sampling_rate",
    "device",
    "status",
    "error",
    "embedding_dim",
    "macro_auc_fold9",
    *[f"auc_{name}" for name in SUPERCLASSES],
    "c_per_class",
    "ms_per_record",
    "timed_records",
    "cpu_peak_mb",
    "gpu_peak_mb",
    "load_seconds",
    "batch_size",
    "machine",
    *INFO_FIELDS,
]


def parse_args(description, sizes=None):
    """The command line shared by the model probes."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--sample", required=True, help="folder of prepare_sample.py")
    parser.add_argument("--out", required=True, help="folder for the result rows")
    if sizes:
        parser.add_argument("--size", choices=sizes, default=sizes[0])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--num-timing",
        type=int,
        help="only time this many records, without the quality check",
    )
    args = parser.parse_args()
    args.sample = os.path.expanduser(args.sample)
    args.out = os.path.expanduser(args.out)
    return args


def load_sample(sample_dir, sampling_rate):
    path = os.path.join(sample_dir, f"ptbxl_{sampling_rate}hz.npz")
    with np.load(path) as file:
        return {key: file[key] for key in file.files}


def window_starts(length, window):
    """Start positions of evenly spaced windows that cover the whole signal."""
    if length <= window:
        return [0]
    count = math.ceil(length / window)
    return np.linspace(0, length - window, count).astype(int).tolist()


def embed_leads(embed_series, batch, window):
    """Embeds every lead on its own and concatenates the leads of a record.

    embed_series maps (series, length) to (series, dim). Signals longer than
    window are split into windows, and the window embeddings are averaged.
    """
    records, length = batch.shape[:2]
    series = batch.transpose(0, 2, 1).reshape(-1, length)
    windows = [
        embed_series(series[:, start : start + window])
        for start in window_starts(length, window)
    ]
    return np.mean(windows, axis=0).reshape(records, -1)


class PeakMemory:
    """Peak memory of this process, sampled in a background thread."""

    def __init__(self, interval=0.01):
        self.interval = interval
        self.peak = 0
        self._process = psutil.Process()
        self._stop = threading.Event()

    def _used(self):
        info = self._process.memory_info()
        # windows moves idle memory out of the rss, private still counts it
        return getattr(info, "private", info.rss)

    def _sample(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._used())
            self._stop.wait(self.interval)

    def __enter__(self):
        self.peak = self._used()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._used())


def _cuda(device):
    if device != "cuda":
        return None
    import torch

    return torch.cuda


def _machine(device):
    cuda = _cuda(device)
    if cuda:
        return cuda.get_device_name()
    return platform.processor() or platform.machine()


def embed(embed_fn, signals, batch_size=32, device="cpu", warmup=1):
    """Embeds signals of shape (N, length, leads) batch by batch.

    embed_fn maps a batch to a (batch, dim) numpy array. The warmup batches
    are not timed. Returns the embeddings and the seconds, number of records
    and peak memory of the run.
    """
    cuda = _cuda(device)
    for start in range(0, min(warmup * batch_size, len(signals)), batch_size):
        embed_fn(signals[start : start + batch_size])
    if cuda:
        cuda.synchronize()
        cuda.reset_peak_memory_stats()

    batches = []
    with PeakMemory() as memory:
        began = time.perf_counter()
        for start in range(0, len(signals), batch_size):
            batch = embed_fn(signals[start : start + batch_size])
            batches.append(np.asarray(batch, dtype=np.float32))
        if cuda:
            cuda.synchronize()
        seconds = time.perf_counter() - began

    stats = {"seconds": seconds, "records": len(signals)}
    if cuda:
        # windows also counts the gpu memory in the memory of the process
        stats["gpu_peak"] = cuda.max_memory_allocated()
    else:
        stats["cpu_peak"] = memory.peak
    return np.concatenate(batches), stats


def macro_auc(train_x, train_y, train_folds, validation_x, validation_y):
    """Fits one logistic regression per superclass on frozen embeddings.

    The regularization strength is chosen on the training folds, because the
    embedding sizes of the models differ a lot. The folds share no patients.
    """
    scores = np.zeros(validation_y.shape)
    chosen = []
    for column in range(train_y.shape[1]):
        search = GridSearchCV(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            {"logisticregression__C": C_VALUES},
            scoring="roc_auc",
            cv=PredefinedSplit(train_folds),
        )
        search.fit(train_x, train_y[:, column])
        scores[:, column] = search.predict_proba(validation_x)[:, 1]
        chosen.append(search.best_params_["logisticregression__C"])
    per_class = roc_auc_score(validation_y, scores, average=None)
    return float(per_class.mean()), per_class, chosen


def _error(error):
    message = f"{type(error).__name__}: {error}".splitlines()[0]
    return message[:300]


def _mb(num_bytes):
    return round(num_bytes / 2**20, 1)


def run_probe(
    info,
    load_model,
    make_embed,
    sample_dir,
    out,
    sampling_rates=(100, 500),
    batch_size=32,
    device="cpu",
    num_timing=None,
):
    """Loads a model once and writes one result row per sampling rate.

    info holds the fixed fields of the model, at least its name under
    "model". load_model returns the model. make_embed(model, sampling_rate)
    returns an embed_fn, or None if the model does not accept that rate.
    With num_timing, only that many records are embedded to measure runtime
    and memory, and the quality check is left out.
    """
    base = {
        "model": info["model"],
        "device": device,
        "batch_size": batch_size,
        "machine": _machine(device),
    }
    base.update({field: info.get(field, "") for field in INFO_FIELDS})
    path = os.path.join(out, f"{info['model']}_{device}.json")

    rows = []
    try:
        began = time.perf_counter()
        model = load_model()
        load_seconds = round(time.perf_counter() - began, 1)
    except Exception as error:
        _add_row(rows, {**base, "status": "load_failed", "error": _error(error)}, path)
        return rows

    for sampling_rate in sampling_rates:
        row = {**base, "sampling_rate": sampling_rate, "load_seconds": load_seconds}
        sample = load_sample(sample_dir, sampling_rate)
        try:
            embed_fn = make_embed(model, sampling_rate)
            if embed_fn is None:
                row["status"] = "not_supported"
            elif num_timing is not None:
                signals = sample["train_x"][:num_timing]
                embeddings, stats = embed(embed_fn, signals, batch_size, device)
                row.update(status="ok", embedding_dim=embeddings.shape[1])
                row.update(_costs([stats]))
            else:
                row.update(_full_check(embed_fn, sample, batch_size, device))
        except Exception as error:
            row.update(status="embed_failed", error=_error(error))
        _add_row(rows, row, path)
    return rows


def _full_check(embed_fn, sample, batch_size, device):
    train_x, train_stats = embed(embed_fn, sample["train_x"], batch_size, device)
    validation_x, validation_stats = embed(
        embed_fn, sample["validation_x"], batch_size, device
    )
    macro, per_class, chosen = macro_auc(
        train_x,
        sample["train_y"],
        sample["train_folds"],
        validation_x,
        sample["validation_y"],
    )
    result = {
        "status": "ok",
        "embedding_dim": train_x.shape[1],
        "macro_auc_fold9": round(macro, 4),
        "c_per_class": " ".join(f"{c:g}" for c in chosen),
    }
    for name, auc in zip(SUPERCLASSES, per_class):
        result[f"auc_{name}"] = round(float(auc), 4)
    result.update(_costs([train_stats, validation_stats]))
    return result


def _costs(runs):
    seconds = sum(run["seconds"] for run in runs)
    records = sum(run["records"] for run in runs)
    costs = {
        "ms_per_record": round(1000 * seconds / records, 2),
        "timed_records": records,
    }
    for peak in ("cpu_peak", "gpu_peak"):
        if peak in runs[0]:
            costs[f"{peak}_mb"] = _mb(max(run[peak] for run in runs))
    return costs


def _add_row(rows, row, path):
    """Saves the rows after every sampling rate, a stopped run keeps them."""
    row = {column: row.get(column, "") for column in COLUMNS}
    rows.append(row)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as file:
        json.dump(rows, file, indent=2)

    rate = f" {row['sampling_rate']} Hz" if row["sampling_rate"] else ""
    result = f"{row['model']}{rate}: {row['status']}"
    if row["status"] == "ok":
        if row["macro_auc_fold9"] != "":
            result += f", macro auc {row['macro_auc_fold9']}"
        peak = row["gpu_peak_mb"] or row["cpu_peak_mb"]
        result += f", {row['ms_per_record']} ms/record, {peak} MB"
    elif row["error"]:
        result += f", {row['error']}"
    print(result, flush=True)
