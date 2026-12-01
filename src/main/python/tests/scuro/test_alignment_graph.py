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
import unittest

from systemds.scuro.drsearch.alignment_graph import (
    AlignmentEdge,
    AlignmentGraph,
    MatchingPlan,
)
from systemds.scuro.drsearch.operator_registry import Registry
from systemds.scuro.modality.type import ModalityType
from systemds.scuro.representations.aligned_representation import (
    AlignedRepresentation,
)
from systemds.scuro.representations.alignment import Match


class _Modality:
    def __init__(self, modality_id, data=None, modality_type=ModalityType.TEXT):
        self.modality_id = modality_id
        self.modality_type = modality_type
        self.data = data or []
        self.metadata = [{"idx": i} for i in range(len(self.data))]


class _ReverseAlignment:
    """Matches instance i of the fixated modality to instance n-1-i."""

    name = "reverse"

    def execute(self, fixated, aligned):
        n = len(fixated.data)
        return [Match(i, n - 1 - i, 1.0) for i in range(n)]


def _connect(graph, start_id, to_id, matching, name="op"):
    start, to = graph.nodes[start_id], graph.nodes[to_id]
    start.edges.append(AlignmentEdge(start, to, name, matching, start_id, to_id))


class TestAlignmentGraph(unittest.TestCase):
    def _chain_graph(self):
        # Groups 1 -> 2 -> 3, where group 1 also contains modality 4.
        graph = AlignmentGraph(
            [[_Modality(1), _Modality(4)], [_Modality(2)], [_Modality(3)]]
        )
        _connect(graph, 1, 2, [Match(0, 1, 0.5), Match(1, 0, 0.5)])
        _connect(graph, 2, 3, [Match(0, 0, 1.0), Match(1, None, float("inf"))])
        return graph

    def test_shortest_paths_follow_chain_and_parallel_edges(self):
        graph = self._chain_graph()
        _connect(graph, 1, 3, [Match(0, 0, 0.1)], name="direct")
        _connect(graph, 1, 3, [Match(0, 0, 0.2)], name="direct2")
        paths = graph._shortest_alignment_paths(graph.nodes[1], graph.nodes[3])
        self.assertEqual(
            sorted(p[0].alignment_type for p in paths), ["direct", "direct2"]
        )
        self.assertTrue(all(len(p) == 1 for p in paths))

    def test_variations_skip_unreachable_targets_and_keep_unaligned(self):
        graph = self._chain_graph()
        variations = graph.find_representation_subset_alignments([1, 3])
        # Empty variation first, then only target 3 (1 cannot be reached).
        self.assertEqual(variations[0], [])
        self.assertEqual(len(variations), 2)
        (plan,) = variations[1]
        self.assertEqual(plan.source_representation_id, 1)
        self.assertEqual(len(plan.alignment_sequence), 2)

        no_unaligned = graph.find_representation_subset_alignments(
            [1, 3], include_unaligned=False
        )
        self.assertEqual(len(no_unaligned), 1)

    def test_members_of_a_group_share_its_alignment_plan(self):
        graph = self._chain_graph()
        variations = graph.find_representation_subset_alignments(
            [1, 4, 2], include_unaligned=False
        )
        to_group_2 = [v for v in variations if len(v) == 2]
        self.assertEqual([p.source_representation_id for p in to_group_2[0]], [1, 4])

    def test_register_new_representation_joins_group(self):
        graph = self._chain_graph()
        graph.register_new_representation(2, "rep_node")
        self.assertEqual(graph.get_node("rep_node").group_id, 2)
        with self.assertRaises(KeyError):
            graph.register_new_representation("missing", "other")

    def test_explore_uses_registered_alignment_operators(self):
        registry = Registry()
        registry.add_alignment_operator(
            _ReverseAlignment, [ModalityType.TEXT, ModalityType.TEXT]
        )
        try:
            graph = AlignmentGraph(
                [[_Modality(1, ["a", "b", "c"])], [_Modality(2, ["x", "y", "z"])]]
            )
            graph.explore_and_execute_possible_alignments()
        finally:
            registry._alignment_operators[2][ModalityType.TEXT].remove(
                _ReverseAlignment
            )
        edge_types = [e.alignment_type for e in graph.nodes[1].edges]
        self.assertIn("reverse", edge_types)
        self.assertEqual(graph.nodes[1].edges[0].to.group_id, 2)


class TestAlignedRepresentation(unittest.TestCase):
    def test_reduce_matching_plan_composes_without_mutation(self):
        graph = TestAlignmentGraph()._chain_graph()
        (plan,) = graph.find_representation_subset_alignments(
            [1, 3], include_unaligned=False
        )[0]
        before = [list(e.matching) for e in plan.alignment_sequence]
        matching = AlignedRepresentation.reduce_matching_plan(plan)
        # target 0 -> group 2 instance 0 -> group 1 instance 1
        self.assertEqual(matching[0], Match(0, 1, 1.5))
        self.assertEqual(matching[1].secondary, None)
        self.assertEqual([list(e.matching) for e in plan.alignment_sequence], before)
        # Reducing twice gives the same result.
        self.assertEqual(AlignedRepresentation.reduce_matching_plan(plan), matching)

    def test_transform_reorders_and_marks_unmatched(self):
        source = _Modality(1, ["first", "second"])
        aligned = AlignedRepresentation(
            params={
                "matching_sequence": [Match(0, 1, 0.0), Match(1, None, 0.0)],
                "description": "test",
            }
        ).transform(source)
        self.assertEqual(aligned.data, ["second", ""])
        self.assertTrue(aligned.metadata[1]["unmatched"])
        self.assertEqual(source.data, ["first", "second"])

    def test_description_defaults_to_plan_string(self):
        graph = TestAlignmentGraph()._chain_graph()
        (plan,) = graph.find_representation_subset_alignments(
            [1, 2], include_unaligned=False
        )[0]
        self.assertEqual(AlignedRepresentation(plan).description, str(plan))
        self.assertIsInstance(plan, MatchingPlan)


if __name__ == "__main__":
    unittest.main()
