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
from types import SimpleNamespace

from systemds.scuro.representations.contrastive_learning import ContrasitveLearning


def _modality(ids, prefix):
    return SimpleNamespace(
        data=[f"{prefix}{i}" for i in ids], metadata=[{"id": i} for i in ids]
    )


def _same_id(anchor_metadata, augmentation_metadata):
    return anchor_metadata["id"] == augmentation_metadata["id"]


class TestContrastiveLearning(unittest.TestCase):
    def test_pairs_every_anchor_with_every_augmentation(self):
        (anchor,), (augmentation,), labels = ContrasitveLearning.execute(
            _modality([0, 1], "a"), _modality([0, 1, 1], "b"), [], [], _same_id
        )

        self.assertEqual(len(labels), 6)
        self.assertEqual(labels.count(True), 3)
        self.assertEqual(anchor.data, ["a0"] * 3 + ["a1"] * 3)
        self.assertEqual(augmentation.data, ["b0", "b1", "b1"] * 2)

    def test_max_negatives_per_positive_caps_negatives(self):
        anchors, augmentations, labels = ContrasitveLearning.execute(
            _modality([0, 1], "a"),
            _modality([0, 1, 2, 3], "b"),
            [_modality([0, 1], "x")],
            [],
            _same_id,
            max_negatives_per_positive=1,
        )

        self.assertEqual(labels.count(True), 2)
        self.assertEqual(labels.count(False), 2)
        anchor, extension = anchors
        for i, label in enumerate(labels):
            self.assertEqual(
                label, _same_id(anchor.metadata[i], augmentations[0].metadata[i])
            )
            self.assertEqual(extension.metadata[i], anchor.metadata[i])

    def test_zero_negatives_per_positive_keeps_only_positives(self):
        _, _, labels = ContrasitveLearning.execute(
            _modality([0, 1], "a"),
            _modality([0, 1, 2], "b"),
            [],
            [],
            _same_id,
            max_negatives_per_positive=0,
        )

        self.assertEqual(labels, [True, True])


if __name__ == "__main__":
    unittest.main()
