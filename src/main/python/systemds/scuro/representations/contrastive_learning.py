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
import copy
from functools import reduce
import random


class ContrasitveLearning:
    @staticmethod
    def execute(
        input_anchor_modality,
        input_augmentation_modality,
        input_anchor_extensions,
        input_augmentation_extensions,
        metadata_matching_function,
        max_negatives_per_positive=float("inf"),
    ):
        # Add check for same dimensionality of input modlities and extensions

        def empty_modality_copy(input_modality):
            modality = copy.deepcopy(input_modality)
            if isinstance(modality, list):
                for m in modality:
                    m.data = []
                    m.metadata = []
            else:
                modality.data = []
                modality.metadata = []

            return modality

        anchor_modality = empty_modality_copy(input_anchor_modality)
        augmentation_modality = empty_modality_copy(input_augmentation_modality)
        anchor_extensions = empty_modality_copy(input_anchor_extensions)
        augmentation_extensions = empty_modality_copy(input_augmentation_extensions)

        labels = []

        augmentation_modality_length = len(input_augmentation_modality.data)
        for i in range(len(input_anchor_modality.data)):
            for j in range(augmentation_modality_length):
                anchor_modality.data.append(input_anchor_modality.data[i])
                anchor_modality.metadata.append(input_anchor_modality.metadata[i])

                for m, input_m in zip(anchor_extensions, input_anchor_extensions):
                    m.data.append(input_m.data[i])
                    m.metadata.append(input_m.metadata[i])

                augmentation_modality.data.append(input_augmentation_modality.data[j])
                augmentation_modality.metadata.append(
                    input_augmentation_modality.metadata[j]
                )

                for m, input_m in zip(
                    augmentation_extensions, input_augmentation_extensions
                ):
                    m.data.append(input_m.data[j])
                    m.metadata.append(input_m.metadata[j])

                if metadata_matching_function(
                    input_anchor_modality.metadata[i],
                    input_augmentation_modality.metadata[j],
                ):
                    labels.append(True)
                else:
                    labels.append(False)

            if max_negatives_per_positive == float("inf"):
                continue

            new_labels = labels[-augmentation_modality_length:]
            n_positives = new_labels.count(True)
            max_new_negatives = n_positives * max_negatives_per_positive
            negatives_indices = [
                m + len(labels) - augmentation_modality_length
                for m in range(augmentation_modality_length)
                if not new_labels[m]
            ]
            to_remove = random.sample(
                negatives_indices, k=max(len(negatives_indices) - max_new_negatives, 0)
            )

            for k in sorted(to_remove, reverse=True):
                labels.pop(k)
                for mod in (
                    [
                        anchor_modality,
                        augmentation_modality,
                    ]
                    + anchor_extensions
                    + augmentation_extensions
                ):
                    mod.data.pop(k)
                    mod.metadata.pop(k)

        return (
            [anchor_modality] + anchor_extensions,
            [augmentation_modality] + augmentation_extensions,
            labels,
        )
