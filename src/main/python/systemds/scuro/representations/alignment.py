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
from abc import ABC, abstractmethod
from collections import defaultdict
import copy

import numpy as np


@dataclass
class Match:
    primary: int
    secondary: int
    distance: float


def _empty_like(reference):
    """Type-appropriate 'no match found' placeholder, modeled on `reference`
    (an existing data instance from the same modality) so it survives the
    modality's metadata handlers (e.g. TEXT's `len(data)`) the same way a
    real instance would."""
    if isinstance(reference, str):
        return ""
    if isinstance(reference, np.ndarray):
        return np.zeros_like(reference)
    if isinstance(reference, list):
        return []
    return reference


class Alignment(ABC):
    def __init__(self, name):
        self.name = name

    def execute(self, fixated_modality, aligned_modality):
        primary_descriptor_collections = self._batch_compute_descriptors(
            fixated_modality
        )
        secondary_descriptor_collections = self._batch_compute_descriptors(
            aligned_modality
        )

        matches = []

        for p, p_collection in enumerate(primary_descriptor_collections):
            stats = defaultdict(
                lambda: {
                    "count": 0,
                    "total_distance": 0.0,
                    "best_distance": float("inf"),
                }
            )

            for p_desc in p_collection:
                best_secondary = None
                best_dist = float("inf")

                for s, s_collection in enumerate(secondary_descriptor_collections):
                    for s_desc in s_collection:
                        dist = self.compare(p_desc, s_desc)

                        if dist < best_dist:
                            best_dist = dist
                            best_secondary = s

                if best_secondary is not None:
                    stats[best_secondary]["count"] += 1
                    stats[best_secondary]["total_distance"] += best_dist
                    stats[best_secondary]["best_distance"] = min(
                        stats[best_secondary]["best_distance"], best_dist
                    )

            if not stats:
                matches.append(Match(p, None, float("inf")))
                continue

            best_match = min(
                stats.items(),
                key=lambda item: (
                    -item[1]["count"],  # mehr Votes ist besser
                    item[1]["total_distance"],  # kleinere Gesamtdistanz ist besser
                    item[1]["best_distance"],  # optional weiterer Tie-Breaker
                ),
            )[0]

            result_distance = (
                stats[best_match]["total_distance"] / stats[best_match]["count"]
            )

            matches.append(Match(p, best_match, result_distance))

        return matches

    @staticmethod
    def apply_matching(matching, aligned_modality):
        aligned_modality = copy.deepcopy(aligned_modality)
        original_data = aligned_modality.data
        original_metadata = aligned_modality.metadata

        new_data = [None] * len(matching)
        new_metadata = [None] * len(matching)
        for match in matching:
            if match.secondary is None:
                # No descriptor match was found for this primary instance
                # (e.g. a blank/corrupt frame) -- fill with an empty
                # placeholder instead of crashing, but tag it so it's
                # discoverable if it skews downstream results.
                print(
                    f"Alignment.apply_matching: no match found for primary "
                    f"index {match.primary}; filling with an empty placeholder"
                )
                new_data[match.primary] = _empty_like(original_data[0])
                new_metadata[match.primary] = {
                    **copy.deepcopy(original_metadata[0]),
                    "matching_idx": match.primary,
                    "unmatched": True,
                }
                continue

            new_data[match.primary] = original_data[match.secondary]
            new_metadata[match.primary] = {
                **original_metadata[match.secondary],
                "matching_idx": match.primary,
            }

        # Assign metadata (a plain attribute) before data (a property whose
        # setter eagerly calls update_metadata()) so that trigger only ever
        # sees fully-populated data/metadata, never `None` placeholders.
        aligned_modality.metadata = new_metadata
        aligned_modality.data = new_data

        return aligned_modality

    def _batch_compute_descriptors(self, modality):
        descriptors = []

        if modality.data_loader.chunk_size:
            modality.data_loader.reset()
            while modality.data_loader.next_chunk < modality.data_loader.num_chunks:
                modality.extract_raw_data()
                for d in modality.data:
                    descriptors.append(self.compute_descriptor(d))
        else:
            if not modality.has_data():
                modality.extract_raw_data()
            for d in modality.data:
                descriptors.append(self.compute_descriptor(d))

        return descriptors

    @abstractmethod
    def compute_descriptor(self, segment):
        pass

    @abstractmethod
    def compare(self, a, b):
        pass
