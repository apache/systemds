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

import os
import shutil
import unittest
from types import SimpleNamespace

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from systemds.scuro.dataloader.text_loader import TextLoader
from systemds.scuro.modality.paired_modality import (
    SHAPE_AFFECTING_OPERATIONS,
    PairedModality,
    PairedOperation,
)
from systemds.scuro.modality.type import ModalityType
from systemds.scuro.modality.unimodal_modality import UnimodalModality
from systemds.scuro.representations.bow import BoW

CORPUS = [
    "the cat sat on the mat",
    "dogs chase the ball in the park",
    "a matrix is multiplied by a vector",
]
QUERIES = ["which cat sat", "matrix vector product"]


class TestPairedModality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_file_path = "test_paired_data"
        cls.paths = {}
        for name, texts in [("corpus", CORPUS), ("queries", QUERIES)]:
            path = os.path.join(cls.test_file_path, name)
            os.makedirs(path)
            for i, text in enumerate(texts):
                with open(os.path.join(path, f"{i}.txt"), "w") as f:
                    f.write(text)
            cls.paths[name] = (path + "/", [str(i) for i in range(len(texts))])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.test_file_path)

    def _modality(self, name):
        return UnimodalModality(TextLoader(*self.paths[name]))

    def test_paired_modality_rejects_invalid_modalities(self):
        corpus = self._modality("corpus")
        image = SimpleNamespace(modality_type=ModalityType.IMAGE)

        with self.assertRaises(ValueError):
            PairedModality([corpus])
        with self.assertRaises(ValueError):
            PairedModality([corpus, image])

    def test_fitted_representation_encodes_queries_with_corpus_vocabulary(self):
        pair = PairedModality(
            [self._modality("corpus"), self._modality("queries")],
            [None, SHAPE_AFFECTING_OPERATIONS],
        )

        transformed = pair.apply_representation(
            BoW(params={"ngram_range": 1, "min_df": 1})
        )

        corpus, queries = (np.asarray(m.data) for m in transformed.modalities)
        vectorizer = CountVectorizer().fit(CORPUS)
        np.testing.assert_array_equal(corpus, vectorizer.transform(CORPUS).toarray())
        np.testing.assert_array_equal(queries, vectorizer.transform(QUERIES).toarray())

    def test_operation_is_skipped_where_not_allowed(self):
        queries = self._modality("queries")
        pair = PairedModality(
            [self._modality("corpus"), queries], [None, [PairedOperation.CONTEXT]]
        )

        transformed = pair.apply_representation(BoW())

        self.assertIs(transformed.modalities[1], queries)
        self.assertIsNot(transformed.modalities[0], pair.modalities[0])

    def test_data_is_distributed_to_contained_modalities(self):
        pair = PairedModality([self._modality("corpus"), self._modality("queries")])

        pair.data = [["corpus text"], ["query text"]]

        self.assertEqual(pair.data, [["corpus text"], ["query text"]])
        self.assertEqual(pair.get_default().data, ["corpus text"])


if __name__ == "__main__":
    unittest.main()
