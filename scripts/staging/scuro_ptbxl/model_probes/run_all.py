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
import csv
import json
import os
import subprocess
import sys

from common import COLUMNS

FOLDER = os.path.dirname(os.path.abspath(__file__))
# model, environment, script and options
PROBES = [
    ("scuro_handcrafted", "scuro", ["probe_scuro.py"]),
    ("chronos-bolt-tiny", "chronos", ["probe_chronos.py", "--size", "tiny"]),
    ("chronos-bolt-small", "chronos", ["probe_chronos.py", "--size", "small"]),
    ("chronos-3-tiny", "chronos", ["probe_chronos3.py", "--size", "tiny"]),
    ("chronos-3-small", "chronos", ["probe_chronos3.py", "--size", "small"]),
    ("MOMENT-1-small", "moment", ["probe_moment.py", "--size", "small"]),
    ("MOMENT-1-base", "moment", ["probe_moment.py", "--size", "base"]),
    ("timesfm-2.5-200m", "timesfm", ["probe_timesfm.py"]),
    ("MantisV2", "mantis", ["probe_mantis.py"]),
    ("ecgfounder", "ecg", ["probe_ecgfounder.py"]),
    ("ecg-fm", "ecg", ["probe_ecgfm.py"]),
]


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as file:
        return json.load(file)


def run(command, model, device, path):
    """Runs a probe in its own process, a crash is saved as a row as well."""
    print(f"--- {model} on {device}", flush=True)
    if os.path.exists(path):
        os.remove(path)
    try:
        process = subprocess.run(
            command, stderr=subprocess.PIPE, text=True, errors="replace"
        )
        if process.returncode == 0:
            return
        message = process.stderr.strip() or f"exit code {process.returncode}"
    except OSError as error:
        message = str(error)

    print(message, file=sys.stderr, flush=True)
    row = {"model": model, "device": device, "status": "run_failed"}
    row["error"] = message.splitlines()[-1][:300]
    rows = read_rows(path) + [row]
    with open(path, "w") as file:
        json.dump(rows, file, indent=2)


def merge(out):
    rows = []
    for model, _, _ in PROBES:
        found = []
        for device in ("cuda", "cpu"):
            found += read_rows(os.path.join(out, f"{model}_{device}.json"))
        # a model without results stays in the table
        rows += found or [{"model": model, "status": "not_run"}]
    path = os.path.join(out, "results.csv")
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, COLUMNS, restval="")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Run all probes, merge the rows")
    parser.add_argument("--sample", required=True, help="folder of prepare_sample.py")
    parser.add_argument("--out", required=True, help="folder for the results")
    parser.add_argument(
        "--envs", required=True, help="json file, environment name to python path"
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="cuda also measures the runtime on the cpu",
    )
    parser.add_argument(
        "--num-timing", type=int, default=128, help="records for that cpu runtime"
    )
    parser.add_argument("--only", nargs="+", choices=[model for model, _, _ in PROBES])
    args = parser.parse_args()
    sample, out = os.path.expanduser(args.sample), os.path.expanduser(args.out)
    with open(os.path.expanduser(args.envs), encoding="utf-8") as file:
        envs = json.load(file)
    os.makedirs(out, exist_ok=True)

    for model, environment, (script, *options) in PROBES:
        if args.only and model not in args.only:
            continue
        if environment not in envs:
            print(f"--- {model} skipped, no python for {environment}")
            continue
        command = [envs[environment], os.path.join(FOLDER, script), *options]
        command += ["--sample", sample, "--out", out]
        # the scuro features only run on the cpu
        runs = {"cpu": []}
        if args.device == "cuda" and environment != "scuro":
            timing = ["--num-timing", str(args.num_timing)]
            runs = {"cuda": ["--device", "cuda"], "cpu": timing}
        for device, extra in runs.items():
            path = os.path.join(out, f"{model}_{device}.json")
            run(command + extra, model, device, path)
            merge(out)
    # also when every probe was skipped
    merge(out)


if __name__ == "__main__":
    main()
