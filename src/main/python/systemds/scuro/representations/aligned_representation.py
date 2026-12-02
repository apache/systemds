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

from typing import List, Union

from systemds.scuro.drsearch.alignment_graph import MatchingPlan
from systemds.scuro.representations.alignment import Alignment, Match
from systemds.scuro.representations.representation import Representation


class AlignedRepresentation(Representation):
    """Reorders the instances of a modality according to a matching, so that
    instance ``i`` of the result corresponds to instance ``i`` of the alignment
    target."""

    def __init__(
        self,
        matching_sequence: Union[List[Match], MatchingPlan] = None,
        description: str = None,
        params=None,
    ):
        if params is not None:
            matching_sequence = params.get("matching_sequence", matching_sequence)
            description = params.get("description", description)

        super().__init__("AlignedRepresentation", {})
        if isinstance(matching_sequence, MatchingPlan):
            self.matching = self.reduce_matching_plan(matching_sequence)
            if description is None:
                description = str(matching_sequence)
        else:
            self.matching = list(matching_sequence or [])
        self.description = description

    def transform(self, modality):
        return Alignment.apply_matching(self.matching, modality)

    @staticmethod
    def reduce_matching_plan(matching_plan: MatchingPlan) -> List[Match]:
        """Composes the matchings along the plan's alignment sequence into one
        matching from the target's instances to the source's instances.

        Distances add up along the sequence. An instance that is unmatched at
        any step stays unmatched. The plan and its edges are not modified.
        """
        edges = matching_plan.alignment_sequence
        if not edges:
            raise ValueError("A matching plan needs at least one alignment")

        # primary (instance of the current target) -> (source instance, distance)
        composed = {
            match.primary: (match.secondary, match.distance)
            for match in edges[0].matching
        }
        for edge in edges[1:]:
            next_composed = {}
            for match in edge.matching:
                source, distance = composed.get(match.secondary, (None, None))
                if match.secondary is None or source is None:
                    next_composed[match.primary] = (None, float("inf"))
                else:
                    next_composed[match.primary] = (source, match.distance + distance)
            composed = next_composed

        return [
            Match(primary, source, distance)
            for primary, (source, distance) in sorted(composed.items())
        ]
