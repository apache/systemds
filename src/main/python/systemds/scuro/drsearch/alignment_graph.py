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
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Dict, List, Optional

from systemds.scuro.drsearch.operator_registry import Registry
from systemds.scuro.representations.alignment import Match

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class AlignmentNode:
    """A group of modalities that are implicitly aligned with each other
    (e.g. a video and the audio track extracted from it)."""

    group_id: int
    edges: List["AlignmentEdge"] = field(default_factory=list, repr=False)

    def __hash__(self):
        return hash(self.group_id)

    def __eq__(self, other):
        return isinstance(other, AlignmentNode) and self.group_id == other.group_id


@dataclass
class AlignmentEdge:
    """A computed alignment from ``start`` to ``to``.

    ``matching`` holds one :class:`Match` per instance of the fixated
    representation (``to``): ``primary`` indexes the fixated instances and
    ``secondary`` the instances of the aligned representation (``start``).
    """

    start: AlignmentNode = field(repr=False)
    to: AlignmentNode = field(repr=False)
    alignment_type: str
    matching: List[Match] = field(repr=False)
    aligned_representation_id: int
    fixated_representation_id: int


@dataclass
class MatchingPlan:
    """The chain of alignments that maps the instances of the representation
    ``source_representation_id`` onto the instances of an alignment target."""

    source_representation_id: int
    alignment_sequence: List[AlignmentEdge]

    def __str__(self):
        edges = "".join(
            f"|{edge.alignment_type} -> {edge.fixated_representation_id}"
            for edge in self.alignment_sequence
        )
        return f"{self.source_representation_id}{edges}"


@dataclass
class RepresentationWrapper:
    representation: Any
    group_id: int
    rep_id: Any


class AlignmentGraph:
    """Graph of the alignments that can be computed between groups of
    modalities.

    Every group of implicitly aligned modalities becomes a node. Computing an
    alignment between representations of two groups adds an edge, so that a
    representation can be aligned to any other group that is reachable through
    a chain of alignments.
    """

    def __init__(self, modality_groups):
        """
        :param modality_groups: List of groups, each a list of modalities that
            are already aligned with each other. The first modality's id is
            used as the id of the group.
        """
        self.representations: Dict[Any, RepresentationWrapper] = {}
        self.nodes: Dict[int, AlignmentNode] = {}
        self._create_graph_abstraction_from_mod_groups(modality_groups)

    def explore_and_execute_possible_alignments(self):
        """Computes every registered alignment between the representations of
        two different groups and adds the results as edges to the graph.

        Only representations that carry their modality (the ones the graph was
        created with) are aligned. Representations added through
        :meth:`register_new_representation` share the instance order of their
        group and therefore reuse the group's alignments.
        """
        registry = Registry()
        wrappers = [
            wrapper
            for wrapper in self.representations.values()
            if wrapper.representation is not None
        ]
        for fixated, aligned in product(wrappers, repeat=2):
            if fixated.group_id == aligned.group_id:
                continue

            alignment_operators = registry.get_alignment_operator(
                [
                    fixated.representation.modality_type,
                    aligned.representation.modality_type,
                ]
            )
            for alignment_operator in alignment_operators:
                alignment = alignment_operator()
                matching = alignment.execute(
                    fixated.representation, aligned.representation
                )
                start = self.nodes[aligned.group_id]
                start.edges.append(
                    AlignmentEdge(
                        start,
                        self.nodes[fixated.group_id],
                        alignment.name,
                        matching,
                        aligned.rep_id,
                        fixated.rep_id,
                    )
                )

    def find_representation_subset_alignments(
        self, representation_subset_ids, include_unaligned: bool = True
    ) -> List[List[MatchingPlan]]:
        """Returns every way of aligning the given representations to one
        common target group.

        For each group that can act as the alignment target, every combination
        of shortest alignment paths from the other groups to it yields one
        variation: a list of :class:`MatchingPlan`, one per representation that
        has to be aligned (representations of the target group need none).
        Targets that some group cannot reach are skipped.

        :param representation_subset_ids: Ids of the representations to align
        :param include_unaligned: If True, the first variation is the empty
            plan list, i.e. leaving the representations unaligned
        """
        nodes = []
        for representation_id in representation_subset_ids:
            node = self.get_node(representation_id)
            if node not in nodes:
                nodes.append(node)

        if len(nodes) < 2:
            return [[]]

        variations = [[]] if include_unaligned else []
        for target in nodes:
            path_options = []
            for flexible in nodes:
                if flexible == target:
                    continue
                paths = self._shortest_alignment_paths(flexible, target)
                if not paths:
                    logger.debug(
                        "No alignment path from group %s to group %s",
                        flexible.group_id,
                        target.group_id,
                    )
                    path_options = None
                    break
                path_options.append(paths)

            if path_options is None:
                continue

            for combination in product(*path_options):
                path_per_group = {path[0].start.group_id: path for path in combination}
                variation = []
                for representation_id in representation_subset_ids:
                    group_id = self.get_node(representation_id).group_id
                    if group_id in path_per_group:
                        variation.append(
                            MatchingPlan(
                                representation_id, list(path_per_group[group_id])
                            )
                        )
                variations.append(variation)

        logger.debug("Alignment variations:\n%s", self.format_variations(variations))
        return variations

    @staticmethod
    def _shortest_alignment_paths(
        start_node: AlignmentNode, end_node: AlignmentNode
    ) -> List[List[AlignmentEdge]]:
        """All shortest edge paths from ``start_node`` to ``end_node``. Parallel
        edges (different alignment operators) yield separate paths."""
        depth = {start_node.group_id: 0}
        queue = deque([edge] for edge in start_node.edges)
        shortest_paths = []
        min_path_len = None

        while queue:
            path = queue.popleft()
            if min_path_len is not None and len(path) > min_path_len:
                break

            edge = path[-1]
            if edge.to == end_node:
                min_path_len = len(path)
                shortest_paths.append(path)
                continue

            group_id = edge.to.group_id
            if group_id in depth and depth[group_id] < len(path):
                continue
            depth[group_id] = len(path)

            for next_edge in edge.to.edges:
                queue.append(path + [next_edge])

        return shortest_paths

    @staticmethod
    def format_variations(variations) -> str:
        inner = []
        for variation in variations:
            plans = ",\n".join(f"    {plan}" for plan in variation)
            inner.append(f"  [\n{plans}\n  ]")
        return "[\n" + "\n\n".join(inner) + "\n]"

    def _create_graph_abstraction_from_mod_groups(self, modality_groups):
        for group in modality_groups:
            group_id = group[0].modality_id
            self.nodes[group_id] = AlignmentNode(group_id)

            for modality in group:
                self.representations[modality.modality_id] = RepresentationWrapper(
                    modality, group_id, modality.modality_id
                )

    def register_new_representation(self, existing_id, new_id):
        """Registers ``new_id`` as a representation derived from
        ``existing_id``. It belongs to the same group and therefore shares the
        group's alignments."""
        if new_id in self.representations:
            return

        existing = self.representations.get(existing_id)
        if existing is None:
            raise KeyError(f"Unknown representation id: {existing_id}")

        self.representations[new_id] = RepresentationWrapper(
            None, existing.group_id, new_id
        )

    def get_node(self, representation_id) -> Optional[AlignmentNode]:
        wrapper = self.representations.get(representation_id)
        if wrapper is None:
            raise KeyError(f"Unknown representation id: {representation_id}")
        return self.nodes[wrapper.group_id]
