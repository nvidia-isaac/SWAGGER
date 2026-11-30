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

from pathlib import Path
from typing import Any

import pydantic
import yaml

from swagger.waypoint_graph_generator import WaypointGraphGeneratorConfig


class GraphBuildingConfig(pydantic.BaseModel):
    """Validated graph-building defaults for the REST API service."""

    model_config = pydantic.ConfigDict(extra="forbid")

    skeleton_sample_distance: float = pydantic.Field(
        1.5,
        gt=0.0,
        allow_inf_nan=False,
        description="Maximum distance between skeleton waypoints in meters.",
    )
    boundary_inflation_factor: float = pydantic.Field(
        1.5,
        gt=1.0,
        allow_inf_nan=False,
        description="Unitless boundary inflation factor; must be greater than 1.0.",
    )
    boundary_sample_distance: float = pydantic.Field(
        2.5,
        gt=0.0,
        allow_inf_nan=False,
        description="Distance between obstacle-boundary samples in meters.",
    )
    free_space_sampling_threshold: float = pydantic.Field(
        1.5,
        gt=0.0,
        allow_inf_nan=False,
        description="Maximum distance from obstacles for free-space samples in meters.",
    )
    merge_node_distance: float = pydantic.Field(
        0.25,
        gt=0.0,
        allow_inf_nan=False,
        description="Maximum distance between nodes to merge in meters.",
    )
    min_subgraph_length: float = pydantic.Field(
        0.25,
        gt=0.0,
        allow_inf_nan=False,
        description="Minimum total edge length of retained subgraphs in meters.",
    )
    use_skeleton_graph: bool = pydantic.Field(True, description="Enable skeleton graph generation.")
    use_boundary_sampling: bool = pydantic.Field(True, description="Enable obstacle-boundary sampling.")
    use_free_space_sampling: bool = pydantic.Field(True, description="Enable free-space sampling.")
    use_delaunay_shortcuts: bool = pydantic.Field(True, description="Enable Delaunay shortcut edges.")
    prune_graph: bool = pydantic.Field(True, description="Enable graph pruning.")

    @pydantic.model_validator(mode="before")
    @classmethod
    def accept_integer_distances(cls, values: Any) -> Any:
        """Accept YAML integers for float fields without coercing strings or booleans."""
        if not isinstance(values, dict):
            return values

        normalized = values.copy()
        for name, field_info in cls.model_fields.items():
            value = normalized.get(name)
            if field_info.annotation is float and isinstance(value, int) and not isinstance(value, bool):
                normalized[name] = float(value)
        return normalized

    def to_generator_config(self) -> WaypointGraphGeneratorConfig:
        """Convert the validated service configuration to the library configuration."""
        return WaypointGraphGeneratorConfig(**self.model_dump())


def load_graph_building_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> WaypointGraphGeneratorConfig:
    """Load YAML defaults, apply non-None overrides, and validate the result."""
    values: dict[str, Any] = {}
    if config_path:
        path = Path(config_path)
        try:
            with path.open(encoding="utf-8") as config_file:
                loaded = yaml.safe_load(config_file)
        except OSError as error:
            raise ValueError(f"Unable to read graph configuration '{path}': {error}") from error
        except yaml.YAMLError as error:
            raise ValueError(f"Unable to parse graph configuration '{path}': {error}") from error

        if loaded is not None and not isinstance(loaded, dict):
            raise ValueError(f"Graph configuration '{path}' must contain a YAML mapping.")
        values.update(loaded or {})

    if overrides:
        values.update({key: value for key, value in overrides.items() if value is not None})

    try:
        validated = GraphBuildingConfig.model_validate(values, strict=True)
    except pydantic.ValidationError as error:
        raise ValueError(f"Invalid graph-building configuration:\n{error}") from error
    return validated.to_generator_config()
