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

import json
import os
import shutil
import sys
import tempfile
import unittest
from importlib.util import find_spec
from unittest.mock import patch
import numpy as np

from tests.scuro.data_generator import setup_data
from systemds.scuro.dataloader.audio_loader import AudioLoader, AudioStats
from systemds.scuro.dataloader.base_loader import BaseLoader
from systemds.scuro.dataloader.image_loader import ImageLoader, ImageStats
from systemds.scuro.dataloader.json_loader import JSONLoader
from systemds.scuro.dataloader.text_loader import TextLoader, TextStats
from systemds.scuro.dataloader.timeseries_loader import (
    TimeseriesLoader,
    TimeseriesStats,
    _import_wfdb,
)
from systemds.scuro.dataloader.video_loader import VideoLoader, VideoStats
from systemds.scuro.modality.type import ModalityType


class TestDataLoadersLoadFromFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_file_path = "test_data"
        cls.num_instances = 2
        cls.mods = [
            ModalityType.AUDIO,
            ModalityType.VIDEO,
            ModalityType.TEXT,
            ModalityType.IMAGE,
            ModalityType.TIMESERIES,
        ]
        cls.data_generator = setup_data(cls.mods, cls.num_instances, cls.test_file_path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.test_file_path)

    def test_audio_loader_loads_all_instances(self):
        loader = AudioLoader(
            self.data_generator.get_modality_path(ModalityType.AUDIO),
            self.data_generator.indices,
        )
        data, metadata = loader.load()

        self.assertEqual(len(data), self.num_instances)
        self.assertEqual(len(metadata), self.num_instances)

        for arr in data:
            self.assertIsInstance(arr, np.ndarray)
            self.assertEqual(arr.ndim, 1)

    def test_audio_loader_stats(self):
        loader = AudioLoader(
            self.data_generator.get_modality_path(ModalityType.AUDIO),
            self.data_generator.indices,
        )
        stats = loader.stats

        self.assertIsInstance(stats, AudioStats)
        self.assertEqual(stats.num_instances, 2)
        self.assertEqual(stats.sampling_rate, 16000)
        self.assertEqual(stats.max_length, 32000)
        self.assertAlmostEqual(stats.avg_length, 32000)

    def test_audio_loader_keeps_native_rate(self):
        loader = AudioLoader(
            self.data_generator.get_modality_path(ModalityType.AUDIO),
            self.data_generator.indices,
        )
        data, metadata = loader.load()

        for arr, md in zip(data, metadata):
            self.assertEqual(md["frequency"], 16000)
            self.assertEqual(md["length"], arr.shape[0])
            self.assertEqual(arr.shape[0], loader.stats.max_length)

    def test_audio_loader_resamples_on_request(self):
        loader = AudioLoader(
            self.data_generator.get_modality_path(ModalityType.AUDIO),
            self.data_generator.indices,
            sampling_rate=22050,
        )
        data, metadata = loader.load()

        self.assertEqual(loader.stats.sampling_rate, 22050)
        self.assertEqual(loader.stats.max_length, 44100)
        for arr, md in zip(data, metadata):
            self.assertEqual(md["frequency"], 22050)
            self.assertEqual(arr.shape[0], 44100)

    def test_audio_loader_chunked_matches_full_load(self):
        path = self.data_generator.get_modality_path(ModalityType.AUDIO)
        full_data, full_metadata = AudioLoader(path, self.data_generator.indices).load()
        chunked = AudioLoader(path, self.data_generator.indices, chunk_size=1)

        chunks = list(chunked.iter_loaded_chunks())

        self.assertEqual(len(chunks), self.num_instances)
        for (data, metadata, _), expected, expected_md in zip(
            chunks, full_data, full_metadata
        ):
            self.assertEqual(len(data), 1)
            np.testing.assert_array_equal(data[0], expected)
            self.assertEqual(metadata[0]["frequency"], expected_md["frequency"])

    def test_video_loader_loads_all_instances(self):
        loader = VideoLoader(
            self.data_generator.get_modality_path(ModalityType.VIDEO),
            self.data_generator.indices,
        )
        data, metadata = loader.load()

        self.assertEqual(len(data), self.num_instances)
        self.assertEqual(len(metadata), self.num_instances)

        for arr in data:
            self.assertIsInstance(arr, np.ndarray)
            self.assertEqual(arr.ndim, 4)

    def test_video_loader_stats(self):
        loader = VideoLoader(
            self.data_generator.get_modality_path(ModalityType.VIDEO),
            self.data_generator.indices,
        )
        stats = loader.stats

        self.assertIsInstance(stats, VideoStats)
        self.assertEqual(stats.num_instances, 2)
        self.assertEqual(stats.max_length, 60)
        self.assertEqual(stats.max_width, 160)
        self.assertEqual(stats.max_height, 120)
        self.assertEqual(stats.max_channels, 3)

    def test_text_loader_loads_all_instances(self):
        loader = TextLoader(
            self.data_generator.get_modality_path(ModalityType.TEXT),
            self.data_generator.indices,
        )
        data, metadata = loader.load()

        self.assertEqual(len(data), self.num_instances)
        self.assertEqual(len(metadata), self.num_instances)

        for arr in data:
            self.assertIsInstance(arr, str)

    def test_text_loader_stats(self):
        loader = TextLoader(
            self.data_generator.get_modality_path(ModalityType.TEXT),
            self.data_generator.indices,
        )
        stats = loader.stats

        self.assertIsInstance(stats, TextStats)
        self.assertEqual(stats.num_instances, 2)
        self.assertEqual(stats.max_length, 7)
        self.assertAlmostEqual(stats.avg_length, (7 + 7) / 2.0)

    def test_image_loader_loads_all_instances(self):
        loader = ImageLoader(
            self.data_generator.get_modality_path(ModalityType.IMAGE),
            self.data_generator.indices,
        )
        data, metadata = loader.load()

        self.assertEqual(len(data), self.num_instances)
        self.assertEqual(len(metadata), self.num_instances)

        for arr in data:
            self.assertIsInstance(arr, np.ndarray)
            self.assertEqual(arr.ndim, 3)

    def test_image_loader_stats(self):
        loader = ImageLoader(
            self.data_generator.get_modality_path(ModalityType.IMAGE),
            self.data_generator.indices,
        )
        stats = loader.stats

        self.assertIsInstance(stats, ImageStats)
        self.assertEqual(stats.num_instances, 2)
        self.assertEqual(stats.max_width, 160)
        self.assertEqual(stats.max_height, 120)
        self.assertEqual(stats.max_channels, 3)

    def test_timeseries_loader_loads_all_instances(self):
        loader = TimeseriesLoader(
            self.data_generator.get_modality_path(ModalityType.TIMESERIES),
            self.data_generator.indices,
            ["x", "y"],
        )
        data, metadata = loader.load()

        self.assertEqual(len(data), self.num_instances)
        self.assertEqual(len(metadata), self.num_instances)

        for arr in data:
            self.assertIsInstance(arr, np.ndarray)
            self.assertEqual(arr.ndim, 2)

    def test_timeseries_loader_stats(self):
        loader = TimeseriesLoader(
            self.data_generator.get_modality_path(ModalityType.TIMESERIES),
            self.data_generator.indices,
            ["x", "y"],
        )
        stats = loader.stats

        self.assertIsInstance(stats, TimeseriesStats)
        self.assertEqual(stats.num_instances, 2)
        self.assertEqual(stats.max_length, 10)
        self.assertEqual(stats.num_signals, 2)


class TestFileSanityCheck(unittest.TestCase):
    def test_missing_file_is_named_in_the_error(self):
        with self.assertRaisesRegex(ValueError, "missing_file.npy"):
            BaseLoader.file_sanity_check("missing_file.npy")

    def test_directory_with_files_passes(self):
        with tempfile.TemporaryDirectory() as path:
            open(os.path.join(path, "record.npy"), "wb").close()
            BaseLoader.file_sanity_check(path)
            BaseLoader.file_sanity_check(path + "/")

    def test_empty_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(ValueError, "is empty"):
                BaseLoader.file_sanity_check(path)

    def test_empty_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as path:
            file = os.path.join(path, "empty.npy")
            open(file, "wb").close()
            with self.assertRaisesRegex(ValueError, "is empty"):
                BaseLoader.file_sanity_check(file)


class TestTimeseriesLoaderFormats(unittest.TestCase):
    def setUp(self):
        self.path = tempfile.mkdtemp() + "/"
        self.addCleanup(shutil.rmtree, self.path)

    def test_unsupported_formats_are_rejected(self):
        for file_format in ("mat", "hdf5", "xyz"):
            with self.subTest(file_format=file_format):
                with self.assertRaisesRegex(ValueError, "Unsupported file format"):
                    TimeseriesLoader(self.path, ["0"], ["x"], file_format=file_format)

    def test_signal_names_are_required_for_files_without_lead_names(self):
        for file_format in ("npy", "txt", "csv"):
            with self.subTest(file_format=file_format):
                with self.assertRaisesRegex(ValueError, "signal_names is required"):
                    TimeseriesLoader(self.path, ["0"], file_format=file_format)

    def test_csv_columns_are_selected_by_signal_name(self):
        values = np.arange(20, dtype=np.float32).reshape(10, 2)
        np.savetxt(
            self.path + "0.csv", values, delimiter=",", header="x,y", comments=""
        )
        loader = TimeseriesLoader(
            self.path, ["0"], ["y"], file_format="csv", normalize=False
        )
        data, _ = loader.load()

        self.assertEqual(loader.stats.max_length, 10)
        np.testing.assert_array_equal(data[0], values[:, 1])


class TestTimeseriesLoaderWfdb(unittest.TestCase):
    def test_missing_wfdb_names_the_package(self):
        with patch.dict(sys.modules, {"wfdb": None}):
            with self.assertRaisesRegex(ImportError, "pip install wfdb"):
                _import_wfdb()


@unittest.skipUnless(find_spec("wfdb"), "wfdb is not installed")
class TestTimeseriesLoaderWfdbRecords(unittest.TestCase):
    """A WFDB record is a .hea header and a .dat signal file. The stats only
    need the headers, so the signals are not read before load(). Leads are
    picked by name like in wfdb, so the names win over channel_index."""

    signal_names = ["I", "II", "V1"]

    def setUp(self):
        self.path = tempfile.mkdtemp() + "/"
        self.addCleanup(shutil.rmtree, self.path)
        self.rng = np.random.default_rng(0)
        self.signals = {}
        self._write_record("0", 50, 100)
        self._write_record("1", 40, 100)

    def _write_record(self, name, length, fs, sig_name=None):
        import wfdb

        self.signals[name] = self.rng.random((length, 3))
        wfdb.wrsamp(
            name,
            fs=fs,
            units=["mV"] * 3,
            sig_name=sig_name or self.signal_names,
            p_signal=self.signals[name],
            fmt=["16"] * 3,
            write_dir=self.path,
        )

    def _loader(self, indices=("0", "1"), **kwargs):
        kwargs.setdefault("signal_names", self.signal_names)
        return TimeseriesLoader(self.path, list(indices), file_format="wfdb", **kwargs)

    def test_stats_are_read_from_the_headers(self):
        with patch("wfdb.rdrecord", side_effect=AssertionError("signal was read")):
            stats = self._loader().stats

        self.assertEqual(stats.num_instances, 2)
        self.assertEqual(stats.max_length, 50)
        self.assertEqual(stats.avg_length, 45)
        self.assertEqual(stats.num_signals, 3)

    def test_sampling_rate_is_taken_from_the_header(self):
        for sampling_rate in (None, 100):
            with self.subTest(sampling_rate=sampling_rate):
                loader = self._loader(sampling_rate=sampling_rate)
                self.assertEqual(loader.sampling_rate, 100)
                self.assertEqual(loader.stats.sampling_rate, 100)

    def test_sampling_rate_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            self._loader(sampling_rate=500)

        self._write_record("2", 50, 500)
        with self.assertRaisesRegex(ValueError, "different sampling rates"):
            self._loader(indices=("0", "2"))

    def test_loads_all_records(self):
        data, metadata = self._loader(normalize=False).load()

        self.assertEqual(len(data), 2)
        self.assertEqual(len(metadata), 2)
        for arr, name in zip(data, ("0", "1")):
            self.assertEqual(arr.dtype, np.float32)
            np.testing.assert_allclose(arr, self.signals[name], atol=1e-4)

    def test_signals_keep_the_given_data_type(self):
        for data_type in (np.float64, np.float16, "float64"):
            with self.subTest(data_type=data_type):
                data, _ = self._loader(data_type=data_type, normalize=False).load()
                self.assertEqual(data[0].dtype, np.dtype(data_type))
                np.testing.assert_allclose(data[0], self.signals["0"], atol=1e-3)

        with self.assertRaisesRegex(ValueError, "only be loaded as float"):
            self._loader(data_type=np.int32)

    def test_chunked_load_matches_full_load(self):
        full_data, _ = self._loader().load()
        chunks = list(self._loader(chunk_size=1).iter_loaded_chunks())

        self.assertEqual(len(chunks), 2)
        for (data, _, _), expected in zip(chunks, full_data):
            self.assertEqual(len(data), 1)
            np.testing.assert_array_equal(data[0], expected)

    def test_all_leads_are_loaded_without_signal_names(self):
        loader = self._loader(signal_names=None, normalize=False)
        data, metadata = loader.load()

        self.assertEqual(loader.signal_names, self.signal_names)
        self.assertEqual(metadata[0]["signal_names"], self.signal_names)
        np.testing.assert_allclose(data[0], self.signals["0"], atol=1e-4)

    def test_leads_are_selected_by_name_or_index(self):
        for case, kwargs, names, columns in (
            ("names", {"signal_names": ["V1", "I"]}, ["V1", "I"], [2, 0]),
            ("one name", {"signal_names": ["II"]}, ["II"], 1),
            ("index list", {"channel_index": [2, 0]}, ["V1", "I"], [2, 0]),
            ("one index", {"channel_index": 1}, ["II"], 1),
            ("negative index", {"channel_index": -1}, ["V1"], 2),
            ("names win", {"signal_names": ["V1"], "channel_index": 0}, ["V1"], 2),
        ):
            with self.subTest(case=case):
                kwargs = {"signal_names": None, **kwargs}
                loader = self._loader(normalize=False, **kwargs)
                data, metadata = loader.load()
                self.assertEqual(loader.signal_names, names)
                self.assertEqual(metadata[0]["signal_names"], names)
                self.assertEqual(loader.stats.num_signals, len(names))
                np.testing.assert_allclose(
                    data[0], self.signals["0"][:, columns], atol=1e-4
                )

    def test_unknown_leads_raise(self):
        with self.assertRaisesRegex(ValueError, r"\['XX'\] not found"):
            self._loader(signal_names=["II", "XX"])
        with self.assertRaises(IndexError):
            self._loader(signal_names=None, channel_index=3)

    def test_records_with_other_leads_raise(self):
        self._write_record("2", 50, 100, sig_name=["I", "II", "V2"])
        with self.assertRaisesRegex(ValueError, "Record 2 has signals"):
            self._loader(indices=("0", "2"))


class TestJSONLoaderFields(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_file_path = "test_json_fields_data"
        os.makedirs(cls.test_file_path, exist_ok=True)
        cls.indices = ["0", "1"]
        cls.json_path = os.path.join(cls.test_file_path, "dialogue.json")
        with open(cls.json_path, "w") as f:
            json.dump(
                {
                    index: {"utterance": f"utt {index}", "context": ["a", "b"]}
                    for index in cls.indices
                },
                f,
            )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.test_file_path)

    def test_single_field(self):
        data, _ = JSONLoader(self.json_path, self.indices, "utterance").load()
        self.assertEqual(data, ["utt 0", "utt 1"])

    def test_list_of_fields_is_joined_in_order(self):
        loader = JSONLoader(self.json_path, self.indices, ["context", "utterance"])
        data, _ = loader.load()
        self.assertEqual(data, ["a b utt 0", "a b utt 1"])
        self.assertEqual(loader.stats.max_length, len("a b utt 0"))


if __name__ == "__main__":
    unittest.main()
