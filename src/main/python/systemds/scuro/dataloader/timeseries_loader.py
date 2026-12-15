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
from dataclasses import dataclass
import os
import numpy as np
from typing import List, Optional, Union


from systemds.scuro.dataloader.base_loader import BaseLoader
from systemds.scuro.modality.type import ModalityType


def _import_wfdb():
    try:
        import wfdb
    except ImportError as error:
        raise ImportError(
            "Reading WFDB records requires the optional 'wfdb' package. "
            "Install it with 'pip install wfdb'."
        ) from error
    return wfdb


@dataclass
class TimeseriesStats:
    max_length: int
    num_instances: int
    num_signals: int
    output_shape: tuple
    output_shape_is_known: bool
    avg_length: float
    sampling_rate: int


class TimeseriesLoader(BaseLoader):
    def __init__(
        self,
        source_path: str,
        indices: List[str],
        signal_names: Optional[List[str]] = None,
        data_type: Union[np.dtype, str] = np.float32,
        chunk_size: Optional[int] = None,
        sampling_rate: Optional[int] = None,
        normalize: bool = True,
        file_format: str = "npy",
        modality_type: Optional[ModalityType] = ModalityType.TIMESERIES,
        channel_index: Optional[Union[int, List[int]]] = None,
    ):
        super().__init__(source_path, indices, data_type, chunk_size, modality_type)
        self.signal_names = signal_names
        self.sampling_rate = sampling_rate
        self.normalize = normalize
        self.channel_index = channel_index
        self.file_format = file_format.lower()
        if self.file_format not in ["npy", "txt", "csv", "wfdb"]:
            raise ValueError(f"Unsupported file format: {self.file_format}")
        if self.file_format == "wfdb":
            if np.dtype(data_type).kind != "f":
                raise ValueError(
                    f"WFDB records can only be loaded as float, got {data_type}"
                )
            self._ext = ""
            self._wfdb_channels = self._resolve_wfdb_channels()
            files = [self._record_path(name) + ".hea" for name in self.indices]
        else:
            if signal_names is None:
                raise ValueError(
                    f"signal_names is required for {self.file_format} files"
                )
            files = [
                source_path + name + "." + self.file_format for name in self.indices
            ]
        self.stats = self.cached_stats(
            files,
            {
                "dtype": str(data_type),
                "signals": signal_names,
                "sampling_rate": sampling_rate,
                "format": self.file_format,
                "channel_index": channel_index,
            },
            lambda: self.get_stats(source_path, sampling_rate),
        )
        if self.sampling_rate is None:
            self.sampling_rate = self.stats.sampling_rate

    def extract(self, file: str, index: Optional[Union[str, List[str]]] = None):
        self.file_sanity_check(file + ".hea" if self.file_format == "wfdb" else file)

        data = self._load_data(file)

        if (
            self.channel_index is not None
            and data.ndim > 1
            and self.file_format != "wfdb"
        ):
            data = data[:, self.channel_index]
        elif data.ndim > 1 and len(self.signal_names) == 1:
            data = data.flatten()

        if self.normalize:
            data = self._normalize_signals(data)

        if file:
            self.metadata.append(
                self.modality_type.create_metadata(
                    self.signal_names, data, self.sampling_rate
                )
            )
            self.data.append(data)
        else:
            for i, index in enumerate(self.indices):
                self.metadata.append(
                    self.modality_type.create_metadata(
                        self.signal_names, data[i], self.sampling_rate
                    )
                )
                self.data.append(data[i])

    def _load_data(self, file: str) -> np.ndarray:
        if self.file_format == "npy":
            data = self._load_npy(file)
        elif self.file_format in ["txt", "csv"]:
            with open(file, "r") as f:
                first_line = f.readline()
            if any(name in first_line for name in self.signal_names):
                data = self._load_csv_with_header(file)
            else:
                data = self._load_txt(file)
        elif self.file_format == "wfdb":
            data = self._load_wfdb(file)
        return data

    def _record_path(self, name: str) -> str:
        return os.path.join(self.source_path, name)

    def _resolve_wfdb_channels(self) -> List[int]:
        header = _import_wfdb().rdheader(self._record_path(self.indices[0]))
        self._wfdb_layout = header.sig_name
        if self.signal_names is not None:
            missing = [n for n in self.signal_names if n not in header.sig_name]
            if missing:
                raise ValueError(
                    f"Signals {missing} not found in record {self.indices[0]}, "
                    f"available: {header.sig_name}"
                )
            channels = [header.sig_name.index(n) for n in self.signal_names]
        elif self.channel_index is not None:
            channels = [
                range(header.n_sig)[c] for c in np.atleast_1d(self.channel_index)
            ]
        else:
            channels = list(range(header.n_sig))
        self.signal_names = [header.sig_name[c] for c in channels]
        return channels

    def _check_sampling_rate(self, record_rate, record: str):
        if self.sampling_rate is not None and self.sampling_rate != record_rate:
            raise ValueError(
                f"Sampling rate {self.sampling_rate} does not match the rate "
                f"{record_rate} of record {record}"
            )

    def _load_wfdb(self, file: str) -> np.ndarray:
        data_type = np.dtype(self._data_type)
        # return_res=16 can overflow to inf, so float16 is cast from float32
        record = _import_wfdb().rdrecord(
            file,
            channels=self._wfdb_channels,
            return_res=64 if data_type.itemsize == 8 else 32,
        )
        return record.p_signal.astype(data_type, copy=False)

    def _normalize_signals(self, data: np.ndarray) -> np.ndarray:
        if data.ndim == 1:
            mean = np.mean(data)
            std = np.std(data)
            return (data - mean) / (std + 1e-8)
        else:
            for i in range(data.shape[1]):
                mean = np.mean(data[:, i])
                std = np.std(data[:, i])
                data[:, i] = (data[:, i] - mean) / (std + 1e-8)
            return data

    def _load_npy(self, file: str) -> np.ndarray:
        data = np.load(file).astype(self._data_type, copy=False)
        return data

    def _load_txt(self, file: str) -> np.ndarray:
        data = np.loadtxt(file, dtype=self._data_type)
        return data

    def _load_txt_with_header(self, file: str) -> np.ndarray:
        with open(file, "r") as f:
            header = f.readline().strip().split()

        col_indices = [
            header.index(name) for name in self.signal_names if name in header
        ]
        data = np.loadtxt(file, dtype=self._data_type, skiprows=1, usecols=col_indices)
        return data

    def _load_csv_with_header(self, file: str, delimiter: str = None) -> np.ndarray:
        import pandas as pd

        if delimiter is None:
            with open(file, "r") as f:
                sample = f.read(1024)
            if "," in sample:
                delimiter = ","
            elif "\t" in sample:
                delimiter = "\t"
            else:
                delimiter = " "
        df = pd.read_csv(file, delimiter=delimiter)

        selected = [name for name in self.signal_names if name in df.columns]
        data = df[selected].to_numpy(dtype=self._data_type)
        return data

    def get_stats(self, source_path: str, sampling_rate: int):
        self.file_sanity_check(source_path)
        if self.file_format == "wfdb":
            return self._get_wfdb_stats()
        max_length = 0
        num_instances = 0
        num_signals = 0
        avg_length = 0
        for file_name in self.indices:
            file = source_path + file_name + "." + self.file_format
            data = (
                np.load(file, mmap_mode="r")
                if self.file_format == "npy"
                else self._load_data(file)
            )
            if self.channel_index is not None and data.ndim > 1:
                data = data[:, self.channel_index]
            max_length = max(max_length, data.shape[0])
            avg_length += data.shape[0]
            num_instances += 1
            num_signals = max(num_signals, data.shape[1] if data.ndim > 1 else 1)
        return TimeseriesStats(
            max_length,
            num_instances,
            num_signals,
            (max_length,),
            True,
            avg_length / num_instances,
            sampling_rate,
        )

    def _get_wfdb_stats(self):
        wfdb = _import_wfdb()
        max_length = 0
        avg_length = 0
        sampling_rates = set()
        for name in self.indices:
            header = wfdb.rdheader(self._record_path(name))
            if header.sig_name != self._wfdb_layout:
                raise ValueError(
                    f"Record {name} has signals {header.sig_name}, "
                    f"expected {self._wfdb_layout}"
                )
            self._check_sampling_rate(header.fs, name)
            max_length = max(max_length, header.sig_len)
            avg_length += header.sig_len
            sampling_rates.add(header.fs)
        if len(sampling_rates) > 1:
            raise ValueError(
                f"Records have different sampling rates: {sorted(sampling_rates)}"
            )
        return TimeseriesStats(
            max_length,
            len(self.indices),
            len(self._wfdb_channels),
            (max_length,),
            True,
            avg_length / len(self.indices),
            sampling_rates.pop(),
        )
