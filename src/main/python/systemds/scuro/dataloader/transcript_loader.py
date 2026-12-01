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
import warnings
from typing import List, Optional, Tuple, Union
from faster_whisper import WhisperModel
import numpy as np

from systemds.scuro.dataloader.base_loader import BaseLoader
from systemds.scuro.modality.type import ModalityType
from systemds.scuro.utils.static_variables import get_device


class TranscriptLoader(BaseLoader):
    def __init__(
        self,
        source_path: str,
        indices: List[str],
        data_type: Union[np.dtype, str] = np.float32,
        chunk_size: Optional[int] = None,
        normalize: bool = True,
        transcribe_model_size: str = "medium",
        device: Optional[str] = None,
        gpu_id: Optional[int] = None,
        load=True,
    ):
        super().__init__(source_path, indices, data_type, chunk_size, ModalityType.TEXT)
        self.model = self._load_model(transcribe_model_size, device, gpu_id)
        self.normalize = normalize
        self.load_data_from_file = load

    @staticmethod
    def _resolve_device(
        device: Optional[str], gpu_id: Optional[int]
    ) -> Tuple[str, int, str]:
        """
        faster-whisper runs on CTranslate2, not torch, so it wants a device
        string plus an index instead of a torch.device. Map get_device() onto
        that triple and pick the compute type that fits the device: float16 on
        GPU, int8 on CPU.
        """
        if device is None:
            torch_device = get_device(gpu_id)
            device = torch_device.type
            device_index = torch_device.index if torch_device.index is not None else 0
        else:
            device_index = gpu_id if gpu_id is not None else 0

        compute_type = "float16" if device == "cuda" else "int8"
        return device, device_index, compute_type

    def _load_model(
        self,
        transcribe_model_size: str,
        device: Optional[str],
        gpu_id: Optional[int],
    ) -> WhisperModel:
        device, device_index, compute_type = self._resolve_device(device, gpu_id)

        try:
            return WhisperModel(
                transcribe_model_size,
                device=device,
                device_index=device_index,
                compute_type=compute_type,
            )
        except Exception as e:  # noqa: BLE001
            if device == "cpu":
                raise
            # A visible torch CUDA device does not guarantee CTranslate2 can use
            # it: it loads its own cuBLAS/cuDNN and fails here when those are
            # missing. Fall back rather than taking the whole run down.
            warnings.warn(
                f"Falling back to CPU transcription: could not load Whisper on "
                f"{device}:{device_index} ({e})"
            )
            return WhisperModel(
                transcribe_model_size, device="cpu", compute_type="int8"
            )

    def extract(self, file: str, index: Optional[Union[str, List[str]]] = None):
        self.file_sanity_check(file)
        segments, _ = self.model.transcribe(file, vad_filter=True)

        for i, seg in enumerate(segments):
            md = self.modality_type.create_metadata(len(seg.text.split()), seg.text)
            md["timestamp_start"] = seg.start
            md["timestamp_end"] = seg.end
            md["text"] = seg.text

            self.metadata.append({**md, "file": file})

            self.data.append(seg.text)
