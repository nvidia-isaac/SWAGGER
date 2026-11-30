# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import dataclasses
import tempfile
import unittest
from pathlib import Path

from scripts.rest_api import parse_arguments
from swagger.rest_api_config import GraphBuildingConfig, load_graph_building_config
from swagger.waypoint_graph_generator import WaypointGraphGeneratorConfig


class TestRestApiConfig(unittest.TestCase):
    """Tests for REST API startup graph configuration."""

    def setUp(self):
        """Create a temporary graph configuration path."""
        self.test_dir = tempfile.TemporaryDirectory()
        self.config_path = Path(self.test_dir.name) / "graph-config.yaml"

    def tearDown(self):
        """Remove temporary configuration files."""
        self.test_dir.cleanup()

    def test_defaults_match_library_defaults(self):
        """Test service defaults remain aligned with the graph library."""
        config = load_graph_building_config()
        self.assertEqual(dataclasses.asdict(config), dataclasses.asdict(WaypointGraphGeneratorConfig()))

    def test_model_fields_define_cli_metadata(self):
        """Test every graph field exposes its CLI type and description."""
        for field_info in GraphBuildingConfig.model_fields.values():
            self.assertIn(field_info.annotation, (float, bool))
            self.assertTrue(field_info.description)

    def test_yaml_values_and_cli_overrides_are_merged(self):
        """Test command-line values override YAML without replacing omissions."""
        self.config_path.write_text(
            """
skeleton_sample_distance: 0.75
boundary_inflation_factor: 2.0
use_boundary_sampling: true
prune_graph: false
""",
            encoding="utf-8",
        )

        config = load_graph_building_config(
            self.config_path,
            {
                "skeleton_sample_distance": 1.25,
                "use_boundary_sampling": False,
                "prune_graph": None,
            },
        )

        self.assertEqual(config.skeleton_sample_distance, 1.25)
        self.assertEqual(config.boundary_inflation_factor, 2.0)
        self.assertFalse(config.use_boundary_sampling)
        self.assertFalse(config.prune_graph)
        self.assertEqual(config.merge_node_distance, 0.25)

    def test_yaml_integers_are_accepted_for_float_fields(self):
        """Test integer YAML scalars are valid for numeric distance fields."""
        self.config_path.write_text(
            """
skeleton_sample_distance: 1
boundary_inflation_factor: 2
merge_node_distance: 1
""",
            encoding="utf-8",
        )

        config = load_graph_building_config(self.config_path)

        self.assertEqual(config.skeleton_sample_distance, 1.0)
        self.assertEqual(config.boundary_inflation_factor, 2.0)
        self.assertEqual(config.merge_node_distance, 1.0)

    def test_python_entrypoint_accepts_graph_config_and_overrides(self):
        """Test the Python entrypoint accepts file and individual options."""
        args = parse_arguments(
            [
                "--graph-config",
                "graph-config.yaml",
                "--skeleton-sample-distance",
                "0.8",
                "--no-use-boundary-sampling",
                "--use-free-space-sampling",
            ]
        )

        self.assertEqual(args.graph_config, "graph-config.yaml")
        self.assertEqual(args.skeleton_sample_distance, 0.8)
        self.assertFalse(args.use_boundary_sampling)
        self.assertTrue(args.use_free_space_sampling)
        self.assertIsNone(args.prune_graph)

    def test_invalid_yaml_configurations_are_rejected(self):
        """Test malformed or invalid graph configurations are rejected."""
        invalid_configs = {
            "non-mapping": "- one\n- two\n",
            "malformed": "skeleton_sample_distance: [\n",
            "unknown field": "unknown_parameter: 1.0\n",
            "incorrect type": 'skeleton_sample_distance: "1.0"\n',
            "incorrect numeric boolean": "skeleton_sample_distance: true\n",
            "invalid distance": "merge_node_distance: 0.0\n",
            "invalid inflation": "boundary_inflation_factor: 1.0\n",
            "incorrect boolean": 'prune_graph: "false"\n',
        }

        for name, contents in invalid_configs.items():
            with self.subTest(name=name):
                self.config_path.write_text(contents, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_graph_building_config(self.config_path)

    def test_missing_config_file_is_rejected(self):
        """Test a missing graph configuration file is rejected."""
        with self.assertRaisesRegex(ValueError, "Unable to read graph configuration"):
            load_graph_building_config(self.config_path)


if __name__ == "__main__":
    unittest.main()
