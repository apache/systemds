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
from typing import List, Optional, Union

import numpy as np

from systemds.scuro.dataloader.base_loader import BaseLoader
import cv2
import pytesseract
from systemds.scuro.modality.type import ModalityType


class OCRLoader(BaseLoader):
    """
    Loads images and extracts their textual content using the Tesseract OCR
    engine. The recognized text is exposed as a TEXT modality so that it can be
    further processed by the text representations.

    Requires the Tesseract binary to be installed on the system as well as the
    ``pytesseract`` python wrapper.
    """

    def __init__(
        self,
        source_path: str,
        indices: List[str],
        data_type: Union[np.dtype, str] = str,
        chunk_size: Optional[int] = None,
        load=True,
        ext=".jpg",
        language: str = "eng",
        config: str = "",
    ):
        """
        :param source_path: The location where the raw images lie
        :param indices: A list of indices as strings corresponding to the file names
        :param data_type: The data type the recognized text is stored as
        :param chunk_size: An optional argument to load the data in chunks
        :param load: Whether the data is read from file
        :param ext: The file extension of the images
        :param language: The language(s) passed to Tesseract (e.g. ``"eng"`` or ``"eng+deu"``)
        :param config: Additional configuration flags forwarded to Tesseract
        """
        super().__init__(
            source_path, indices, data_type, chunk_size, ModalityType.TEXT, ext
        )
        self.load_data_from_file = load
        self.language = language
        self.config = config

    def extract(self, file: str, index: Optional[Union[str, List[str]]] = None):
        self.file_sanity_check(file)

        image = cv2.imread(file, cv2.IMREAD_COLOR)
        # cv2.imread signals an undecodable file by *returning None* rather
        # than raising. Passing that straight into cvtColor reaches OpenCV's
        # native assertion layer, which depending on the build aborts the
        # interpreter outright instead of raising -- killing the process with
        # no Python traceback. Fail loudly here so the caller can log it.
        if image is None:
            raise ValueError(
                f"cv2 could not decode image {file} (unsupported format, or "
                f"truncated/corrupt file)"
            )
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        text = pytesseract.image_to_string(
            image, lang=self.language, config=self.config
        )
        text = text.replace("\n", " ").strip()

        self.metadata.append(
            {
                **self.modality_type.create_metadata(len(text.split()), text),
                "file": file,
            }
        )

        self.data.append(text)
