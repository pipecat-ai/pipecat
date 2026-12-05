#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Print the bike shop's graph as the plain Flows YAML it exports to.

The YAML runs without the graph, joined to the same registry::

    uv run eject.py > flow.yaml

    flow = Flow(FlowConfig.from_file("flow.yaml"), handlers=REGISTRY)
"""

import sys
from pathlib import Path

import yaml
from nodes import REGISTRY

from pipecat.flows.graph import export_flow_config

if __name__ == "__main__":
    graph = Path(__file__).with_name("graph.json").read_text(encoding="utf-8")
    config = export_flow_config(graph, REGISTRY)
    yaml.safe_dump(config.model_dump(mode="json", exclude_unset=True), sys.stdout, sort_keys=False)
