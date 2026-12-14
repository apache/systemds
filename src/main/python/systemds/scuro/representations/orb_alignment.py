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
from systemds.scuro.representations.alignment import Alignment
from systemds.scuro.drsearch.operator_registry import register_alignment_operator
from systemds.scuro.modality.type import ModalityType
from dataclasses import dataclass
import numpy as np
import cv2 as cv


@dataclass
class OrbDescriptor:
    kp: object
    desc: object


@register_alignment_operator(
    [ModalityType.VIDEO, ModalityType.VIDEO],
    [ModalityType.VIDEO, ModalityType.IMAGE],
    [ModalityType.IMAGE, ModalityType.IMAGE],
)
class OrbAlignment(Alignment):
    def __init__(self):
        self.orb = cv.ORB_create()
        self.bfm = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
        super().__init__("OrbAlignment")

    @staticmethod
    def _to_uint8(frame):
        if np.issubdtype(frame.dtype, np.floating):
            return (frame * 255).astype(np.uint8, copy=True)
        return np.asarray(frame, dtype=np.uint8)

    def compute_descriptor(self, segment):
        if segment.ndim == 3:
            kp, desc = self.orb.detectAndCompute(self._to_uint8(segment), None)
            return [OrbDescriptor(kp, desc)]
        if segment.ndim == 4:
            return [
                OrbDescriptor(*self.orb.detectAndCompute(self._to_uint8(frame), None))
                for frame in segment
            ]
        raise ValueError(f"Unexpected segment shape: {segment.shape}")

    def compare(self, a, b):
        if a.desc is None or b.desc is None:
            return float("inf")
        matches = self.bfm.match(a.desc, b.desc)
        good_matches = [m for m in matches if m.distance < 40]

        if len(good_matches) == 0:
            return float("inf")

        return np.median([m.distance for m in good_matches])
