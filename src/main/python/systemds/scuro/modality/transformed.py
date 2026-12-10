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
from typing import Union, List
import inspect
import numpy as np
from systemds.scuro.modality.type import ModalityType
from systemds.scuro.modality.joined import JoinedModality
from systemds.scuro.modality.modality import Modality
from systemds.scuro.representations.window_aggregation import WindowAggregation
from systemds.scuro.representations.aggregate import set_valid_windows
import time
import sys


class TransformedModality(Modality):

    def __init__(
        self,
        modality,
        transformation,
        new_modality_type=None,
        self_contained=True,
        set_data=False,
        aggregate_dim=(0,),
    ):
        """
        Parent class of the different Modalities (unimodal & multimodal)
        :param modality_type: Type of the original modality(ies)
        :param transformation: Representation to be applied on the modality
        """
        if new_modality_type is None:
            new_modality_type = modality.modality_type

        metadata = modality.metadata.copy() if modality.metadata is not None else None
        super().__init__(
            new_modality_type,
            modality.modality_id,
            metadata,
            modality.data_type,
            modality.transform_time,
        )
        if set_data:
            self.data = modality.data

        self.self_contained = (
            self_contained and transformation.self_contained
            if isinstance(transformation, TransformedModality)
            else True
        )
        self.aggregate_dim = aggregate_dim
        self.is_fused = getattr(modality, "is_fused", False)

        if modality.__class__.__name__ == "UnimodalModality":
            for m in self.metadata:
                if "attention_masks" in m:
                    del m["attention_masks"]

    def copy_from_instance(self):
        """
        Create a copy of the transformed modality instance
        """
        return type(self)(self, None, self.modality_type)

    def calculate_memory_usage(self):
        data_bytes = 0
        for instance in self.data:
            data_bytes += self._estimate_data_bytes(instance)

        md_bytes = 0
        for value in self.metadata:
            md_bytes += self._estimate_data_bytes(value)

        total_bytes = (
            data_bytes
            + md_bytes
            + sys.getsizeof(self.data_type)
            + sys.getsizeof(self.modality_id)
            + sys.getsizeof(self.schema)
            + sys.getsizeof(self.stats)
            + sys.getsizeof(self.self_contained)
            + sys.getsizeof(self.transform_time)
            + sys.getsizeof(self.modality_type)
        )
        return total_bytes

    def join(self, right, join_condition):
        chunked_execution = False
        if type(right).__name__.__contains__("Unimodal"):
            if right.data_loader.chunk_size:
                chunked_execution = True
            elif not right.has_data():
                right.extract_raw_data()

        joined_modality = JoinedModality(
            self.modality_type,
            # reduce(or_, [right.modality_type], self.modality_type), #TODO
            self,
            right,
            join_condition,
            chunked_execution,
        )

        if not chunked_execution:
            joined_modality.execute(0)
            joined_modality.joined_right.update_metadata()

        return joined_modality

    def window_aggregation(self, window_size, aggregation):
        w = WindowAggregation(aggregation, window_size)
        transformed_modality = TransformedModality(
            self, w, self_contained=self.self_contained
        )
        start = time.time()
        transformed_modality.data = w.execute(self)
        set_valid_windows(transformed_modality, w.valid_windows)
        transformed_modality.transform_time += time.time() - start
        return transformed_modality

    def context(self, context_operator):
        transformed_modality = TransformedModality(
            self, context_operator, self_contained=self.self_contained
        )
        start = time.time()
        # Context operators that only annotate metadata (e.g. the
        # SentenceBoundarySplitIndices family records text spans) return None.
        # Keep the original data in that case, as UnimodalModality.context does.
        data = context_operator.execute(self)
        transformed_modality.data = self.data if data is None else data
        set_valid_windows(
            transformed_modality, getattr(context_operator, "valid_windows", None)
        )
        transformed_modality.transform_time += time.time() - start
        return transformed_modality

    def dimensionality_reduction(self, dimensionality_reduction_operator):
        transformed_modality = TransformedModality(
            self, dimensionality_reduction_operator, self_contained=self.self_contained
        )
        start = time.time()
        if len(self.data[0].shape) >= 3:
            return self
        else:
            try:
                data = np.array(self.data)
                if len(data.shape) >= 3:
                    data = data.reshape(data.shape[0], -1)
                transformed_modality.data = dimensionality_reduction_operator.execute(
                    data
                )
            except:
                transformed_modality.data = self._padded_dimensionality_reduction(
                    dimensionality_reduction_operator
                )

        transformed_modality.transform_time += time.time() - start
        return transformed_modality

    def apply_representation(self, representation, aggregation=None):
        start = time.time()
        transform_sig = inspect.signature(representation.transform)
        if "aggregation" in transform_sig.parameters:
            new_modality = representation.transform(self, aggregation=aggregation)
        else:
            new_modality = representation.transform(self)
        new_modality.update_metadata()
        new_modality.transform_time += time.time() - start
        new_modality.self_contained = representation.self_contained
        return new_modality

    def combine(self, other: Union[Modality, List[Modality]], fusion_method):
        """
        Combines two or more modalities with each other using a dedicated fusion method
        :param other: The modality to be combined
        :param fusion_method: The fusion method to be used to combine modalities
        """
        fused_modality = TransformedModality(
            self, fusion_method, ModalityType.EMBEDDING
        )
        fused_modality.is_fused = True
        modalities = self.create_modality_list(other)
        start_time = time.time()
        fused_modality.data = fusion_method.transform(modalities)
        end_time = time.time()
        fused_modality.transform_time += (end_time - start_time) + sum(
            getattr(m, "transform_time", 0) or 0 for m in modalities[1:]
        )
        return fused_modality

    def create_modality_list(self, other: Union[Modality, List[Modality]]):
        modalities = [self]
        if isinstance(other, list):
            modalities.extend(other)
        else:
            modalities.append(other)

        return modalities

    def _padded_dimensionality_reduction(self, dimensionality_reduction_operator):
        all_outputs = []
        batch_size = 1024 if len(self.data[0].shape) >= 3 else len(self.data)
        ndim = self.data[0].ndim
        start = 0
        while start < len(self.data):
            end = min(start + batch_size, len(self.data))
            max_shape = tuple(
                max(a.shape[i] for a in self.data[start:end]) for i in range(ndim)
            )

            padded = []
            for a in self.data[start:end]:
                pad_width = tuple((0, max_shape[i] - a.shape[i]) for i in range(ndim))
                padded.append(np.pad(a, pad_width=pad_width, mode="constant"))
            padded = np.array(padded)
            end = min(start + batch_size, len(self.data))

            if len(padded.shape) >= 3:
                padded = padded.reshape(padded.shape[0], -1)

            out = dimensionality_reduction_operator.execute(padded)
            all_outputs.append(out)
            start = end
        return np.concatenate(all_outputs, axis=0)

    def _estimate_data_bytes(self, instance):
        if isinstance(instance, np.ndarray):
            return instance.nbytes
        elif isinstance(instance, list):
            return sum(self._estimate_data_bytes(item) for item in instance)
        elif isinstance(instance, dict):
            return sum(self._estimate_data_bytes(item) for item in instance.values())
        else:
            return sys.getsizeof(instance)
