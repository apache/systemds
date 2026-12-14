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
from importlib import import_module
from typing import Iterable, Union, List
from functools import reduce
import math
from systemds.scuro.modality.type import ModalityType
from systemds.scuro.representations.representation import Representation

_BUILTIN_MODULES = {
    ModalityType.AUDIO: (
        "covarep_audio_features",
        "image_bind",
        "mel_spectrogram",
        "mfcc",
        "spectrogram",
        "timeseries_representations",
        "wav2vec",
    ),
    ModalityType.TEXT: (
        "bert",
        "bow",
        "clip",
        "glove",
        "image_bind",
        "tfidf",
        "word2vec",
    ),
    ModalityType.IMAGE: (
        "clip",
        "color_histogram",
        "image_bind",
        "openface",
        "resnet",
        "vgg",
    ),
    ModalityType.VIDEO: (
        "openface",
        "clip",
        "color_histogram",
        "image_bind",
        "resnet",
        "swin_video_transformer",
        "vgg",
        "x3d",
    ),
    ModalityType.TIMESERIES: ("timeseries_representations",),
    ModalityType.PHYSIOLOGICAL: (
        "physiological_representations",
        "timeseries_representations",
    ),
    ModalityType.EMBEDDING: ("tabular_features",),
}
_CONTEXT_MODULES = {
    ModalityType.AUDIO: ("window_aggregation",),
    ModalityType.TEXT: ("text_context", "text_context_with_indices"),
    ModalityType.VIDEO: ("window_aggregation",),
    ModalityType.TIMESERIES: ("physiological_window", "window_aggregation"),
    ModalityType.PHYSIOLOGICAL: ("physiological_window", "window_aggregation"),
}
_FUSION_MODULES = (
    "average",
    "concatenation",
    "hadamard",
    "max",
    "multimodal_attention_fusion",
    "sum",
)
_DIMENSIONALITY_REDUCTION_MODULES = ("mlp_averaging",)
_ALIGNMENT_MODULES = ("orb_alignment", "pHash_alignment")
_OPTIONAL_MODULES = {"image_bind"}
_loaded_builtin_modules = set()


def load_builtin_operators(
    modality_types: Iterable[ModalityType], include_fusion: bool = False
):
    modules = set()
    for modality_type in modality_types:
        modules.update(_BUILTIN_MODULES.get(modality_type, ()))
        modules.update(_CONTEXT_MODULES.get(modality_type, ()))
        if modality_type == ModalityType.EMBEDDING:
            modules.update(_DIMENSIONALITY_REDUCTION_MODULES)
    if include_fusion:
        modules.update(_FUSION_MODULES)
    for module_name in sorted(modules - _loaded_builtin_modules):
        try:
            import_module(f"systemds.scuro.representations.{module_name}")
        except ImportError:
            if module_name not in _OPTIONAL_MODULES:
                raise
        _loaded_builtin_modules.add(module_name)


def load_alignment_operators():
    for module_name in _ALIGNMENT_MODULES:
        if module_name in _loaded_builtin_modules:
            continue
        import_module(f"systemds.scuro.representations.{module_name}")
        _loaded_builtin_modules.add(module_name)


class Registry:
    """
    A registry for all representations per modality.
    The representations are stored in a dictionary where a specific modality type is the key.
    Implemented as a singleton.
    """

    _instance = None
    _representations = {}
    _context_operators = {}
    _fusion_operators = []
    _context_representation_operators = {}
    _dimensionality_reduction_operators = {}
    _expensive_representations = {}
    _alignment_operators = {}

    def __new__(cls):
        if not cls._instance:
            cls._instance = super().__new__(cls)
            for m_type in ModalityType:
                cls._representations[m_type] = []
                cls._expensive_representations[m_type] = []
        return cls._instance

    def set_fusion_operators(self, fusion_operators):
        if isinstance(fusion_operators, list):
            type(self)._fusion_operators = fusion_operators
        else:
            type(self)._fusion_operators = [fusion_operators]

    def set_representations(self, modality_type, representations):
        if isinstance(representations, list):
            self._representations[modality_type] = representations
        else:
            self._representations[modality_type] = [representations]

    def set_expensive_representations(self, modality_type, representations):
        if isinstance(representations, list):
            self._expensive_representations[modality_type] = representations
        else:
            self._expensive_representations[modality_type] = [representations]

    def set_context_operators(self, modality_type, context_operators):
        if isinstance(context_operators, list):
            self._context_operators[modality_type] = context_operators
        else:
            self._context_operators[modality_type] = [context_operators]

    def set_context_representation_operators(
        self, modality_type, context_representation_operators
    ):
        if isinstance(context_representation_operators, list):
            self._context_representation_operators[modality_type] = (
                context_representation_operators
            )
        else:
            self._context_representation_operators[modality_type] = [
                context_representation_operators
            ]

    def add_representation(
        self, representation: Representation, modality: ModalityType
    ):
        self._representations[modality].append(representation)

    def add_context_operator(self, context_operator, modality_type):
        if not isinstance(modality_type, list):
            modality_type = [modality_type]
        for m_type in modality_type:
            if not m_type in self._context_operators.keys():
                self._context_operators[m_type] = []
            self._context_operators[m_type].append(context_operator)

    def add_fusion_operator(self, fusion_operator):
        type(self)._fusion_operators.append(fusion_operator)

    def add_dimensionality_reduction_operator(
        self, dimensionality_reduction_operator, modality_type
    ):
        if not isinstance(modality_type, list):
            modality_type = [modality_type]
        for m_type in modality_type:
            if not m_type in self._dimensionality_reduction_operators.keys():
                self._dimensionality_reduction_operators[m_type] = []
            self._dimensionality_reduction_operators[m_type].append(
                dimensionality_reduction_operator
            )

    def add_context_representation_operator(
        self, context_representation, modality_type
    ):
        if not isinstance(modality_type, list):
            modality_type = [modality_type]
        for m_type in modality_type:
            if not m_type in self._context_representation_operators.keys():
                self._context_representation_operators[m_type] = []
            self._context_representation_operators[m_type].append(
                context_representation
            )

    def add_expensive_representation(
        self, representation: Representation, modality: ModalityType
    ):
        self._expensive_representations[modality].append(representation)

    def get_representations(self, modality: ModalityType):
        load_builtin_operators((modality,))
        return self._representations[modality]

    def get_not_self_contained_representations(self, modality: ModalityType):
        reps = []
        for rep in self.get_representations(modality):
            if not rep().self_contained:
                reps.append(rep)
        return reps

    def get_context_operators(self, modality_type):
        load_builtin_operators((modality_type,))
        if modality_type not in self._context_operators.keys():
            return []
        return self._context_operators[modality_type]

    def get_dimensionality_reduction_operators(self, modality_type):
        load_builtin_operators((modality_type,))
        return self._dimensionality_reduction_operators.get(modality_type, [])

    def get_fusion_operators(self):
        load_builtin_operators((), include_fusion=True)
        return type(self)._fusion_operators

    def get_fusion_operator_by_name(self, fusion_name):
        for fusion in type(self)._fusion_operators:
            if fusion.__name__ == fusion_name:
                return fusion
        return None

    def get_representation_by_name(self, representation_name, modality_type):
        for representation in self._context_operators:
            if representation.__name__ == representation_name:
                return representation, True

        if modality_type is not None:
            for representation in self._representations[modality_type]:
                if representation.__name__ == representation_name:
                    return representation, False

        return None, False

    def get_context_representations(self, modality_type):
        return self._context_representation_operators.get(modality_type, [])

    def get_context_lenghts_for_modality(self, modality_type, statistics):
        if modality_type == ModalityType.AUDIO:
            window_lengths = [
                0.010,
                0.020,
                0.050,
                0.075,
                0.100,
                0.5,
                1,
                2,
                5,
                10,
            ]  # seconds

        if (
            modality_type == ModalityType.TIMESERIES
            or modality_type == ModalityType.PHYSIOLOGICAL
        ):
            window_lengths = [0.5, 0.75, 1, 2, 5, 10, 30, 60]  # seconds

        if modality_type == ModalityType.VIDEO:
            window_lengths = [0.5, 1, 2, 5, 10]  # seconds

        if (
            modality_type == ModalityType.AUDIO
            or modality_type == ModalityType.TIMESERIES
            or modality_type == ModalityType.PHYSIOLOGICAL
        ):
            max_length_in_seconds = statistics.max_length / statistics.sampling_rate
            window_lengths = [
                length for length in window_lengths if length <= max_length_in_seconds
            ]

            effective_window_lenghts = [
                statistics.sampling_rate * length for length in window_lengths
            ]
            num_windows = [
                math.ceil(statistics.avg_length / length)
                for length in effective_window_lenghts
            ]
            return self._drop_windows_below_min_count(
                effective_window_lenghts, num_windows
            )

        if modality_type == ModalityType.VIDEO:
            max_length_in_seconds = statistics.max_length / statistics.fps
            window_lengths = [
                length for length in window_lengths if length <= max_length_in_seconds
            ]

            effective_window_lenghts = [
                statistics.fps * length for length in window_lengths
            ]
            num_windows = [
                math.ceil(statistics.avg_length / length)
                for length in effective_window_lenghts
            ]
            return self._drop_windows_below_min_count(
                effective_window_lenghts, num_windows
            )

    MIN_TUNABLE_NUM_WINDOWS = 5

    def _drop_windows_below_min_count(self, effective_window_lenghts, num_windows):
        filtered = [
            (length, count)
            for length, count in zip(effective_window_lenghts, num_windows)
            if count >= self.MIN_TUNABLE_NUM_WINDOWS and length >= 1
        ]
        if not filtered:
            return effective_window_lenghts, num_windows
        lengths, counts = zip(*filtered)
        return list(lengths), list(counts)

    def get_expensive_representations(self, modality: ModalityType):
        return self._expensive_representations[modality]

    def add_alignment_operator(self, alignment_operator, modality_combination):
        n_modalities = len(modality_combination)
        combined_modality = reduce(lambda a, b: a | b, modality_combination)

        if n_modalities not in self._alignment_operators:
            self._alignment_operators[n_modalities] = {}

        if combined_modality not in self._alignment_operators[n_modalities]:
            self._alignment_operators[n_modalities][combined_modality] = []

        self._alignment_operators[n_modalities][combined_modality].append(
            alignment_operator
        )

    def get_alignment_operator(self, modality_combination: List[ModalityType]):
        load_alignment_operators()
        n_modalities = len(modality_combination)
        combined_modality = reduce(lambda a, b: a | b, modality_combination)

        try:
            return self._alignment_operators[n_modalities][combined_modality]
        except KeyError:
            return []


def is_expensive_representation(representation: Representation):
    registry = Registry()
    for modality in registry._expensive_representations:
        if representation in registry._expensive_representations[modality]:
            return True
    return False


def register_representation(modalities: Union[ModalityType, List[ModalityType]]):
    """
    Decorator to register representation for a specific modality.
    :param modalities: The modalities for which the representation is to be registered
    """
    if isinstance(modalities, ModalityType):
        modalities = [modalities]

    def decorator(cls):
        for modality in modalities:
            if modality not in ModalityType:
                raise f"Modality {modality} not in ModalityTypes please add it to constants.py ModalityTypes first!"

            Registry().add_representation(cls, modality)
        return cls

    return decorator


def register_dimensionality_reduction_operator(modality_type):
    """
    Decorator to register a dimensionality reduction operator.
    """

    def decorator(cls):
        Registry().add_dimensionality_reduction_operator(cls, modality_type)
        return cls

    return decorator


def register_context_representation_operator(modality_type):
    """
    Decorator to register a context representation operator.
    """

    def decorator(cls):
        Registry().add_context_representation_operator(cls, modality_type)
        return cls

    return decorator


def register_context_operator(modality_type):
    """
    Decorator to register a context operator.

    @param modality_type: The modality type for which the context operator is to be registered
    """

    def decorator(cls):
        Registry().add_context_operator(cls, modality_type)
        return cls

    return decorator


def register_fusion_operator():
    """
    Decorator to register a fusion operator.
    """

    def decorator(cls):
        Registry().add_fusion_operator(cls)
        return cls

    return decorator


def register_expensive_representation(
    modalities: Union[ModalityType, List[ModalityType]],
):
    """
    Decorator to register an expensive representation for a specific modality.
    :param modalities: The modalities for which the representation is to be registered
    """
    if isinstance(modalities, ModalityType):
        modalities = [modalities]

    def decorator(cls):
        for modality in modalities:
            Registry().add_expensive_representation(cls, modality)
        return cls

    return decorator


def register_alignment_operator(*modality_combinations: List[ModalityType]):
    """
    Decorator to register an alignment operator
    """

    def decorator(cls):
        for combination in modality_combinations:
            Registry().add_alignment_operator(cls, combination)
        return cls

    return decorator
