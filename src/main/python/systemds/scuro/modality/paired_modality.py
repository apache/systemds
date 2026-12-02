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
from enum import Enum
from typing import List

from systemds.scuro.modality.indexed import IndexedModality
from systemds.scuro.modality.unimodal_modality import UnimodalModality
from systemds.scuro.representations.representation import FitRequirement


class PairedOperation(Enum):
    """
    Operations that a ``PairedModality`` can delegate to its contained
    modalities. The operation is only applied to a contained modality if it is
    listed among that modality's allowed operations, otherwise it is skipped and
    the modality is passed through unchanged.
    """

    REPRESENTATION = "representation"
    CONTEXT = "context"
    AGGREGATION = "aggregation"
    WINDOW_AGGREGATION = "window_aggregation"
    DIMENSIONALITY_REDUCTION = "dimensionality_reduction"
    PADDING = "padding"


#: Every operation that changes an embedding's shape or the space it lives in.
#:
#: A retrieval pair's query side has to receive all of these or it silently
#: stops being comparable with the corpus: whatever stage runs on the corpus
#: alone leaves the query at the bare representation's own output width, and
#: the two can no longer be ranked against each other. ``PADDING`` is the one
#: operation that is legitimately corpus-only -- padding a question out to the
#: corpus's instance length is meaningless -- so it is the only one left out.
#:
#: Pass this as the query side's ``allowed_operations`` entry:
#: ``PairedModality([corpus, query], [None, SHAPE_AFFECTING_OPERATIONS])``.
SHAPE_AFFECTING_OPERATIONS = frozenset(PairedOperation) - {PairedOperation.PADDING}


class PairedModality:
    """
    Wraps two (or more) unimodal modalities of the same type and applies the
    same transformations and representations to all of them, mirroring the
    interface of :class:`UnimodalModality`.

    For every operation an ``allowed_operations`` specification decides, per
    modality, whether the operation is applied. If an operation is not allowed
    for a given modality (e.g. padding is not possible for it), the operation is
    skipped for that modality and it is passed through unchanged.
    """

    #: Which contained modality a representation with an unsupervised fit
    #: requirement is fitted on, with every other side merely transformed by
    #: that fitted state (see :meth:`apply_representation`). Index 0 is the corpus by convention in every
    #: retrieval pair, and a vocabulary belongs to the corpus, not to the
    #: handful of short questions asked against it. A class attribute rather
    #: than a constructor argument so the subclasses that rebuild a pair
    #: (``_wrap``, ``copy_from_instance``) carry it without restating it.
    fit_modality_index = 0

    def __init__(self, modalities, allowed_operations=None, default_modality_index=0):
        """
        :param modalities: List of modalities to pair. They must all share the
            same modality type.
        :param allowed_operations: Optional specification of which operations
            are possible for each modality. Either ``None`` (all operations
            allowed for every modality) or a list parallel to ``modalities``
            where each entry is ``None`` (all allowed) or an iterable of
            :class:`PairedOperation` (or their string values).
        :param default_modality_index: Index of the modality that represents the
            pair when a single value is requested (data, metadata, type, ...).
        """
        if len(modalities) < 2:
            raise ValueError("PairedModality requires at least two modalities")

        for modality in modalities[1:]:
            if modality.modality_type != modalities[0].modality_type:
                raise ValueError("Modalities must have the same type")

        if not 0 <= default_modality_index < len(modalities):
            raise ValueError("default_modality_index is out of range")

        self.modalities = list(modalities)
        self.default_modality_index = default_modality_index
        # Strong reference to a shared-memory wrapper assigned through the
        # ``data`` setter -- see the comment there for why dropping it segfaults.
        self._shared_memory_backing = None
        self.allowed_operations = self._normalize_allowed_operations(
            allowed_operations, len(self.modalities)
        )

    # ------------------------------------------------------------------
    # Allowed operation handling
    # ------------------------------------------------------------------
    def _normalize_allowed_operations(self, allowed_operations, n):
        if allowed_operations is None:
            return [set(PairedOperation) for _ in range(n)]

        if len(allowed_operations) != n:
            raise ValueError(
                "allowed_operations must have one entry per modality "
                f"({n} expected, {len(allowed_operations)} given)"
            )

        normalized = []
        for ops in allowed_operations:
            if ops is None:
                normalized.append(set(PairedOperation))
            else:
                normalized.append({self._to_operation(op) for op in ops})
        return normalized

    @staticmethod
    def _to_operation(operation):
        if isinstance(operation, PairedOperation):
            return operation
        return PairedOperation(operation)

    def _is_allowed(self, index, operation):
        return operation in self.allowed_operations[index]

    # ------------------------------------------------------------------
    # Delegation helpers
    # ------------------------------------------------------------------
    def _apply_to_each(self, operation, fn):
        """
        Applies ``fn(modality, index)`` to every contained modality for which
        ``operation`` is allowed and passes the others through unchanged, then
        wraps the results in a new ``PairedModality``.
        """
        results = []
        for index, modality in enumerate(self.modalities):
            if self._is_allowed(index, operation):
                results.append(fn(modality, index))
            else:
                results.append(modality)
        return self._wrap(results)

    def _wrap(self, modalities):
        wrapped = PairedModality(
            modalities, self.allowed_operations, self.default_modality_index
        )
        # An operation can hand back a contained modality unchanged (e.g.
        # AggregatedRepresentation returns its input when the dimensions
        # already match), so the new pair may hold data that is still views
        # into this pair's shared-memory segment. Carry the reference that
        # keeps that segment mapped, or those views dangle as soon as this
        # pair is released.
        wrapped._shared_memory_backing = self._shared_memory_backing
        return wrapped

    # ------------------------------------------------------------------
    # UnimodalModality-compatible interface
    # ------------------------------------------------------------------
    def extract_raw_data(self):
        for modality in self.modalities:
            modality.extract_raw_data()

    def context(self, context_operator):
        return self._apply_to_each(
            PairedOperation.CONTEXT,
            lambda modality, index: modality.context(context_operator),
        )

    def apply_aggregated_representation(self, aggregated_representation):
        """
        Applies an ``AggregatedRepresentation`` to every contained modality for
        which ``AGGREGATION`` is allowed.

        ``RepresentationDag`` dispatches an ``AggregatedRepresentation`` as
        ``operation.transform(modality)`` rather than through a modality
        method, which for a pair hands the representation *this* object. Its
        ``.data`` is one array per contained modality, so the aggregation reads
        the pair's two modalities as two "instances" and reduces across them --
        raising on a ragged corpus and collapsing the pair on a uniform one.
        Fan out instead, like every other operation kind.
        """
        return self._apply_to_each(
            PairedOperation.AGGREGATION,
            lambda modality, index: aggregated_representation.transform(modality),
        )

    def aggregate(self, aggregation_function):
        return self._apply_to_each(
            PairedOperation.AGGREGATION,
            lambda modality, index: modality.aggregate(aggregation_function),
        )

    def window_aggregation(self, window_size, aggregation):
        return self._apply_to_each(
            PairedOperation.WINDOW_AGGREGATION,
            lambda modality, index: modality.window_aggregation(
                window_size, aggregation
            ),
        )

    def dimensionality_reduction(self, dimensionality_reduction_operator):
        return self._apply_to_each(
            PairedOperation.DIMENSIONALITY_REDUCTION,
            lambda modality, index: modality.dimensionality_reduction(
                dimensionality_reduction_operator
            ),
        )

    def apply_representation(self, representation, aggregation=None):
        """
        Applies ``representation`` to every contained modality for which
        ``REPRESENTATION`` is allowed.

        A representation that has to be fitted on its input (an unsupervised
        fit requirement, e.g. the BoW/TF-IDF vocabulary or a Word2Vec model) is
        fitted once on :attr:`fit_modality_index` and that fitted state is used
        to transform every side. Fitting each side on its own would put the
        pair into unrelated feature spaces that cannot be compared.
        """
        if (
            getattr(representation, "fit_requirement", FitRequirement.NONE)
            is FitRequirement.UNSUPERVISED
        ):
            fit_modality = self.modalities[self.fit_modality_index]
            self._materialize(fit_modality)
            fit_state = representation.fit(self._index(fit_modality))
            return self._apply_to_each(
                PairedOperation.REPRESENTATION,
                lambda modality, index: self._transform_fitted(
                    modality, representation, fit_state, aggregation
                ),
            )

        return self._apply_to_each(
            PairedOperation.REPRESENTATION,
            lambda modality, index: self._transform(
                modality, index, representation, aggregation
            ),
        )

    @staticmethod
    def _materialize(modality):
        if not modality.has_data():
            modality.extract_raw_data()

    @staticmethod
    def _index(modality):
        return IndexedModality(modality, range(len(modality.data)))

    def _transform_fitted(self, modality, representation, fit_state, aggregation):
        self._materialize(modality)
        return representation.transform_fitted(
            self._index(modality), fit_state, aggregation=aggregation
        ).modality

    def apply_representations(self, representations, aggregation=None, parallel=False):
        """
        Applies a list of representations to every contained modality.
        :return: Dict mapping representation name to the resulting PairedModality
        """
        return {
            representation.name: self.apply_representation(representation, aggregation)
            for representation in representations
        }

    def _transform(self, modality, index, representation, aggregation):
        # Padding is bundled into the representation step for unimodal
        # modalities, so it is gated separately here.
        if isinstance(modality, UnimodalModality):
            return modality.apply_representation(
                representation,
                aggregation=aggregation,
                apply_padding=self._is_allowed(index, PairedOperation.PADDING),
            )
        return modality.apply_representation(representation, aggregation=aggregation)

    def pad(self, value=0, max_len=None):
        for index, modality in enumerate(self.modalities):
            if self._is_allowed(index, PairedOperation.PADDING):
                modality.pad(value=value, max_len=max_len)
        return self

    def flatten(self, padding=False):
        for index, modality in enumerate(self.modalities):
            do_pad = padding and self._is_allowed(index, PairedOperation.PADDING)
            modality.flatten(padding=do_pad)
        return self

    def copy_from_instance(self):
        return PairedModality(
            [modality.copy_from_instance() for modality in self.modalities],
            self.allowed_operations,
            self.default_modality_index,
        )

    # ------------------------------------------------------------------
    # Access to the representative (default) modality
    # ------------------------------------------------------------------
    def get_default(self):
        return self.modalities[self.default_modality_index]

    @property
    def modality_type(self):
        return self.get_default().modality_type

    @property
    def schema(self):
        return self.get_default().schema

    @property
    def modality_id(self):
        return self.get_default().modality_id

    @property
    def data_type(self):
        return self.get_default().data_type

    @property
    def self_contained(self):
        # AggregatedRepresentation.transform (and any other representation that
        # builds a TransformedModality from its input) reads this off the
        # modality it is handed, which for a paired search is this object.
        return self.get_default().self_contained

    @property
    def data(self):
        # Return the data of *all* contained modalities so that whenever the
        # pipeline reads ``.data`` to store, cache, serialize or hand it to a
        # task, no modality is dropped and paired results stay meaningful. The
        # result is a list aligned with ``self.modalities`` (index i holds the
        # data of modality i). Use ``get_default().data`` if you specifically
        # need the representative modality's array.
        return [modality.data for modality in self.modalities]

    @data.setter
    def data(self, value):
        # Distribute per-modality data back so the round-trip
        # (read ``.data`` -> materialize/restore -> write ``.data``) keeps every
        # modality intact. ``value`` is normally the (possibly shared-memory
        # backed) counterpart of what the getter returned, i.e. a sequence
        # aligned with ``self.modalities``. Fall back to assigning the default
        # modality for anything that is not such a sequence.
        # A shared-memory wrapper (duck-typed by ``shm_name``) hands out numpy
        # *views* into its mapped segment, and unmaps that segment as soon as it
        # is garbage collected -- so distributing ``value[i]`` below without
        # keeping ``value`` itself alive leaves every contained modality holding
        # views into freed memory, and the next read or pickle of them is a
        # use-after-free (SIGSEGV, no traceback, and in a spawned-worker
        # pipeline it surfaces only as returncode -11). Since the getter returns
        # a fresh list, this object is otherwise the pair's only reference to
        # the wrapper: hold it for as long as the views can be reached.
        if hasattr(value, "shm_name"):
            self._shared_memory_backing = value

        # ``add_shared_memory_candidate`` takes its *nested* branch for a pair,
        # because the getter's ``[modality_0_data, modality_1_data]`` is exactly
        # a list-of-lists-of-arrays, and the resulting wrapper's ``len`` is its
        # group count -- which equals ``len(self.modalities)``, so distributing
        # one group per contained modality is the right thing to do.
        if (
            value is not None
            and hasattr(value, "__len__")
            and len(value) == len(self.modalities)
        ):
            for modality, modality_data in zip(self.modalities, value):
                modality.data = modality_data
        else:
            self.get_default().data = value

    @property
    def stats(self):
        return self.get_default().stats

    @property
    def data_loader(self):
        # The scheduler inspects the leaf modality's data_loader (e.g. for
        # chunk_size) when grouping leaf-dependent nodes.
        return self.get_default().data_loader

    @property
    def metadata(self):
        return self.get_default().metadata

    @property
    def transform_time(self):
        return sum(modality.transform_time for modality in self.modalities)

    def has_data(self):
        return self.get_default().has_data()

    def has_metadata(self):
        return self.get_default().has_metadata()

    def get_stats(self):
        return self.get_default().get_stats()

    def estimate_peak_memory_bytes(self):
        return self.get_default().estimate_peak_memory_bytes()

    def calculate_memory_usage(self):
        # The result cache calls this on the (transformed) modality it stores.
        return self.get_default().calculate_memory_usage()

    # ------------------------------------------------------------------
    # Container conveniences
    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.modalities)

    def __iter__(self):
        return iter(self.modalities)

    def __getitem__(self, index):
        return self.modalities[index]
