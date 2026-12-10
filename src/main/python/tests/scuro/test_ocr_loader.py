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

import shutil
import sys
import unittest
from unittest.mock import MagicMock, patch

from systemds.scuro.modality.type import ModalityType
from tests.scuro.data_generator import setup_data


class TestOCRLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_file_path = "test_ocr_data"
        cls.num_instances = 2
        cls.data_generator = setup_data(
            [ModalityType.IMAGE], cls.num_instances, cls.test_file_path
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.test_file_path)

    def _load(self, **kwargs):
        pytesseract = MagicMock()
        pytesseract.image_to_string.return_value = "Slide title\nfirst point\n"
        with patch.dict(sys.modules, {"pytesseract": pytesseract}):
            sys.modules.pop("systemds.scuro.dataloader.ocr_loader", None)
            from systemds.scuro.dataloader.ocr_loader import OCRLoader

            loader = OCRLoader(
                self.data_generator.get_modality_path(ModalityType.IMAGE),
                self.data_generator.indices,
                **kwargs,
            )
            data, metadata = loader.load()
        return loader, data, metadata, pytesseract

    def test_ocr_loader_returns_recognized_text_per_image(self):
        loader, data, _, _ = self._load()

        self.assertEqual(loader.modality_type, ModalityType.TEXT)
        self.assertEqual(data, ["Slide title first point"] * self.num_instances)

    def test_ocr_loader_records_source_file_in_metadata(self):
        loader, _, metadata, _ = self._load()

        self.assertEqual(
            [md["file"] for md in metadata],
            loader.get_file_names(self.data_generator.indices),
        )

    def test_ocr_loader_forwards_language_and_config(self):
        _, _, _, pytesseract = self._load(language="eng+deu", config="--psm 6")

        _, kwargs = pytesseract.image_to_string.call_args
        self.assertEqual(kwargs, {"lang": "eng+deu", "config": "--psm 6"})


if __name__ == "__main__":
    unittest.main()
