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

import argparse

import uvicorn

import swagger.endpoints as endpoints
from swagger.rest_api_config import (
    GraphBuildingConfig,
    load_graph_building_config,
)


def parse_arguments(args: list[str] | None = None):
    """Parse service and graph-building command-line arguments."""
    parser = argparse.ArgumentParser(description="The SWAGGER REST API service.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind the service to.")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind the service to.")
    parser.add_argument(
        "--log_level",
        type=str,
        default="info",
        help="Log level",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
    )
    parser.add_argument(
        "--graph-config",
        type=str,
        help="Path to a YAML file containing service-wide graph-building defaults.",
    )
    for name, field_info in GraphBuildingConfig.model_fields.items():
        option = f"--{name.replace('_', '-')}"
        if field_info.annotation is float:
            parser.add_argument(option, dest=name, type=float, default=None, help=field_info.description)
        elif field_info.annotation is bool:
            parser.add_argument(
                option,
                dest=name,
                action=argparse.BooleanOptionalAction,
                default=None,
                help=field_info.description,
            )
        else:
            raise TypeError(f"Unsupported graph-building parameter type for '{name}': {field_info.annotation}")
    return parser.parse_args(args)


def run(host: str, port: int, log_level: str, graph_config):
    """Run the versioned REST API with the resolved graph defaults."""
    versioned_app = endpoints.get_versioned_app(graph_config=graph_config)
    uvicorn.run(versioned_app, host=host, port=port, log_level=log_level)


def main():
    """Load startup configuration and launch the REST API service."""
    args = parse_arguments()
    overrides = {name: getattr(args, name) for name in GraphBuildingConfig.model_fields}
    try:
        graph_config = load_graph_building_config(args.graph_config, overrides)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    run(args.host, args.port, args.log_level, graph_config)


if __name__ == "__main__":
    main()
