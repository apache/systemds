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
import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple, Union, Any, Hashable, Optional
from systemds.scuro.modality.modality import Modality
from systemds.scuro.modality.transformed import TransformedModality
from systemds.scuro.representations.representation import (
    Representation as UnimodalRepresentation,
)
from systemds.scuro.representations.aggregated_representation import (
    AggregatedRepresentation,
)
from systemds.scuro.representations.context import Context
from systemds.scuro.representations.dimensionality_reduction import (
    DimensionalityReduction,
)
from systemds.scuro.utils.identifier import get_op_id, get_node_id
from systemds.scuro.drsearch.algebra import (
    ALL_LAWS,
    AlgebraConfig,
    canonical_id,
    count_explicit_prep,
    count_violations,
    explicit_fusion_operands,
    explicit_prep_on,
    typecheck,
)
from systemds.scuro.representations.fusion import Fusion
import time
from collections import Counter, OrderedDict, defaultdict, deque


def apply_aggregated_representation(modality, aggregated_representation):
    """Apply an ``AggregatedRepresentation`` through the modality where it
    knows how, and directly otherwise.

    ``AggregatedRepresentation`` is dispatched as
    ``operation.transform(modality)`` instead of through a method on the
    modality, so a container modality never gets the chance to fan it out
    over what it contains. ``PairedModality`` exposes
    ``apply_aggregated_representation`` for exactly that.
    """
    fan_out = getattr(modality, "apply_aggregated_representation", None)
    if fan_out is not None:
        return fan_out(aggregated_representation)
    return aggregated_representation.transform(modality)


def pushdown_aggregation_for_node(
    node_parameters: Optional[Dict[str, Any]],
) -> Optional[AggregatedRepresentation]:
    if not node_parameters:
        return None
    pushdown_config = node_parameters.get("_pushdown_aggregation")
    if pushdown_config is None:
        return None
    return AggregatedRepresentation(params=pushdown_config)


class LRUCache:
    def __init__(self, max_size: int = 256):
        self.max_size = max_size
        self._cache: "OrderedDict[Hashable, Any]" = OrderedDict()

    def get(self, key: Hashable) -> Optional[Any]:
        if key not in self._cache:
            return None
        value = self._cache.pop(key)
        self._cache[key] = value
        return value

    def put(self, key: Hashable, value: Any) -> None:
        if key in self._cache:
            self._cache.pop(key)
        elif len(self._cache) >= self.max_size:
            self._cache.popitem(last=False)
        self._cache[key] = value

    def __len__(self) -> int:
        return len(self._cache)


@dataclass
class RepresentationNode:
    node_id: str
    operation: Any
    inputs: List[str]
    modality_id: str = None
    representation_index: int = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    gpu_id: int = None
    aggregation: AggregatedRepresentation = None


@dataclass
class RepresentationDag:

    def __init__(self, nodes: List[Any], root_node_id, dag_id: int = None):
        self.dag_id = dag_id
        self.root_node_id = root_node_id
        self.nodes = self.filter_connected_nodes(nodes)

    def filter_connected_nodes(self, nodes):
        node_map = {node.node_id: node for node in nodes}

        if self.root_node_id not in node_map:
            return []

        visited = set()
        stack = [self.root_node_id]

        while stack:
            current_id = stack.pop()
            if current_id not in visited:
                visited.add(current_id)

                current_node = node_map[current_id]
                for input_id in current_node.inputs:
                    if input_id in node_map and input_id not in visited:
                        stack.append(input_id)

        return [node for node in nodes if node.node_id in visited]

    def to_spec(self) -> Dict[str, Any]:
        order = self._topological_order()
        relabel = {node_id: f"n{i}" for i, node_id in enumerate(order)}

        nodes = []
        for node_id in order:
            node = self.get_node_by_id(node_id)
            operation = getattr(node, "operation", None)
            nodes.append(
                {
                    "id": relabel[node_id],
                    "op": (
                        getattr(operation, "__name__", None)
                        if operation is not None
                        else None
                    ),
                    "params": {
                        k: _spec_safe(v)
                        for k, v in sorted((node.parameters or {}).items())
                    },
                    "inputs": [relabel[i] for i in node.inputs if i in relabel],
                    "modality_id": node.modality_id,
                    "representation_index": node.representation_index,
                    "aggregation": (
                        type(node.aggregation).__name__
                        if node.aggregation is not None
                        else None
                    ),
                }
            )

        return {
            "root": relabel.get(self.root_node_id),
            "nodes": nodes,
            "representation_names": self.get_represntation_names(),
        }

    def pipeline_id(self) -> str:
        blob = json.dumps(self.to_spec(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(blob.encode()).hexdigest()[:16]

    def canonical_id(self, laws=ALL_LAWS, invariant=False) -> str:
        return canonical_id(self, laws, invariant)

    def _topological_order(self) -> List[str]:
        node_map = {node.node_id: node for node in self.nodes}
        visited = []
        seen = set()

        def visit(node_id):
            if node_id in seen or node_id not in node_map:
                return
            seen.add(node_id)
            for input_id in sorted(node_map[node_id].inputs or []):
                visit(input_id)
            visited.append(node_id)

        visit(self.root_node_id)
        for node_id in sorted(node_map):
            visit(node_id)
        return visited

    def get_leaf_nodes(self) -> List[str]:
        leaf_nodes = []
        for node in self.nodes:
            if not node.inputs:
                leaf_nodes.append(node.node_id)
        return leaf_nodes

    def get_node_by_id(self, node_id: str):
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        return None

    def get_children(self, node_id: str) -> List[str]:
        children = []
        for node in self.nodes:
            if node_id in node.inputs:
                children.append(node.node_id)
        return children

    def get_first_level_nodes(self) -> List[str]:
        leaf_nodes = set(self.get_leaf_nodes())
        first_level_nodes = []

        for node in self.nodes:
            if node.node_id in leaf_nodes:
                continue

            if node.inputs and all(input_id in leaf_nodes for input_id in node.inputs):
                first_level_nodes.append(node.node_id)

        return first_level_nodes

    def get_first_level_node_set(self) -> set:
        return set(self.get_first_level_nodes())

    def validate(self) -> bool:
        node_ids = {node.node_id for node in self.nodes}

        if self.root_node_id not in node_ids:
            return False

        for node in self.nodes:
            for input_id in node.inputs:
                if input_id not in node_ids:
                    return False

        visited = set()

        def has_cycle(node_id: str, path: set) -> bool:
            if node_id in path:
                return True
            if node_id in visited:
                return False
            path.add(node_id)
            visited.add(node_id)
            node = self.get_node_by_id(node_id)
            for input_id in node.inputs:
                if has_cycle(input_id, path.copy()):
                    return True
            return False

        return not has_cycle(self.root_node_id, set())

    def _get_node_representation_label(self, node: RepresentationNode) -> str:
        if not node.operation:
            if node.representation_index is None:
                return f"modality={node.modality_id}"
            return (
                f"modality={node.modality_id}, "
                f"representation_index={node.representation_index}"
            )

        try:
            operation_instance = node.operation(params=node.parameters)
            if hasattr(operation_instance, "name"):
                return str(operation_instance.name)
        except Exception:
            pass

        if hasattr(node.operation, "__name__"):
            return str(node.operation.__name__)
        return str(node.operation)

    def to_graphviz(self, graph_name: str = "RepresentationDag", rankdir: str = "BT"):
        try:
            from graphviz import Digraph
        except ImportError as exc:
            raise ImportError(
                "Graphviz visualization requires the 'graphviz' Python package. "
                "Install it with 'pip install graphviz' and ensure Graphviz "
                "binaries are available on your PATH."
            ) from exc

        graph = Digraph(name=graph_name)
        graph.attr(rankdir=rankdir)

        for node in self.nodes:
            node_label = f"{node.node_id}\\n{self._get_node_representation_label(node)}"
            node_shape = "ellipse" if not node.inputs else "box"
            node_attributes = {"shape": node_shape}
            if node.node_id == self.root_node_id:
                node_attributes["style"] = "bold"
            graph.node(node.node_id, label=node_label, **node_attributes)

        for node in self.nodes:
            for input_id in node.inputs:
                graph.edge(input_id, node.node_id)

        return graph

    def render_graphviz(
        self,
        output_path: str,
        format: str = "png",
        view: bool = False,
        cleanup: bool = True,
    ) -> str:
        graph = self.to_graphviz()
        return graph.render(
            filename=output_path, format=format, view=view, cleanup=cleanup
        )

    def _compute_leaf_signature(self, node) -> Hashable:
        return ("leaf", node.modality_id, node.representation_index)

    def _compute_node_signature(self, node, input_sig_tuple) -> Hashable:
        op_cls = node.operation
        params_items = tuple(sorted((node.parameters or {}).items()))
        return ("op", op_cls, params_items, input_sig_tuple)

    def get_represntation_names(self) -> str:
        representation_names = []
        visited = set()

        def visit_node(node_id):
            if node_id in visited:
                return
            node = self.get_node_by_id(node_id)
            for input_id in node.inputs:
                visit_node(input_id)
            visited.add(node_id)
            if node.operation is not None:
                representation_names.append(node.operation().name)

        visit_node(self.root_node_id)
        return " -> ".join(representation_names)

    def execute(
        self,
        modalities: List[Modality],
        task=None,
        external_cache: Optional[LRUCache] = None,
        enable_cache=True,
        rep_cache: Dict[Any, TransformedModality] = None,
        consumer_count: Dict[str, int] = None,
        gpu_id: int = None,
        node_cache=None,
        execution_cache=None,
    ) -> Union[Dict[str, TransformedModality], TransformedModality]:

        execution_keys = {}

        def execution_key(node_id: str):
            if execution_cache is None:
                return None
            if node_id in execution_keys:
                return execution_keys[node_id]
            node = self.get_node_by_id(node_id)
            if not node.inputs:
                modality = get_modality_by_id_and_instance_id(
                    modalities, int(node.modality_id), node.representation_index
                )
                key = execution_cache.modality_key(modality)
            else:
                key = execution_cache.representation_key(
                    node.operation,
                    node.parameters,
                    [execution_key(input_id) for input_id in node.inputs],
                )
            execution_keys[node_id] = key
            return key

        def execute_node(node_id: str, task) -> TransformedModality:
            if (
                node_cache is None
                or node_id == self.root_node_id
                or not self.get_node_by_id(node_id).inputs
            ):
                return compute_node(node_id, task)
            cached = node_cache.get(node_id)
            if cached is not None:
                return cached
            start = time.perf_counter()
            result = compute_node(node_id, task)
            node_cache.put(node_id, result, time.perf_counter() - start)
            return result

        def compute_node(node_id: str, task) -> TransformedModality:
            if external_cache is not None:
                cached = external_cache.get(node_id)
                if cached is not None:
                    return cached

            node = self.get_node_by_id(node_id)

            if not node.inputs:
                modality = get_modality_by_id_and_instance_id(
                    modalities, int(node.modality_id), node.representation_index
                )

                return modality

            input_mods = [execute_node(input_id, task) for input_id in node.inputs]
            is_unimodal = len(input_mods) == 1

            def run_operation():
                node_operation = node.operation(params=node.parameters)
                if gpu_id is not None and hasattr(node_operation, "gpu_id"):
                    node_operation.gpu_id = gpu_id
                if execution_cache is not None and hasattr(
                    node_operation, "intermediate_cache"
                ):
                    node_operation.intermediate_cache = execution_cache.intermediates
                if len(input_mods) == 1:
                    # It's a unimodal operation
                    if isinstance(node_operation, Context):
                        result = input_mods[0].context(node_operation)
                    elif isinstance(node_operation, DimensionalityReduction):
                        result = input_mods[0].dimensionality_reduction(node_operation)
                    elif isinstance(node_operation, AggregatedRepresentation):
                        result = apply_aggregated_representation(
                            input_mods[0], node_operation
                        )
                    # Alignment graph integration (not enabled yet):
                    # elif isinstance(node_operation, AlignedRepresentation):
                    #     result = node_operation.transform(input_mods[0])
                    elif isinstance(node_operation, UnimodalRepresentation):
                        if rep_cache is not None:
                            result = rep_cache[node_operation.name]
                        else:
                            agg = pushdown_aggregation_for_node(node.parameters)
                            result = input_mods[0].apply_representation(
                                node_operation, aggregation=agg
                            )
                else:
                    # It's a fusion operation
                    fusion_op = node_operation
                    if getattr(fusion_op, "needs_training", False):
                        raise RuntimeError(
                            "Fitted representations require SplitAwareDAGEvaluator"
                        )
                    result = input_mods[0].combine(input_mods[1:], fusion_op)
                return result

            def run_layers(layer_names):
                node_operation = node.operation(params=node.parameters)
                if gpu_id is not None and hasattr(node_operation, "gpu_id"):
                    node_operation.gpu_id = gpu_id
                return input_mods[0].apply_representation_layers(
                    node_operation,
                    layer_names,
                    aggregation=pushdown_aggregation_for_node(node.parameters),
                )

            layer_sweep = (
                execution_cache.layer_sweep(node_id)
                if execution_cache is not None and is_unimodal and rep_cache is None
                else None
            )
            if layer_sweep and hasattr(input_mods[0], "apply_representation_layers"):
                result = execution_cache.get_or_compute_layer(
                    node.operation,
                    node.parameters,
                    [execution_key(input_id) for input_id in node.inputs],
                    layer_sweep,
                    run_layers,
                    run_operation,
                )
            elif execution_cache is not None and is_unimodal:
                result = execution_cache.get_or_compute_representation(
                    node.operation, execution_key(node_id), run_operation
                )
            else:
                result = run_operation()

            if (
                enable_cache
                and external_cache is not None
                and is_unimodal
                and (consumer_count is None or consumer_count.get(node_id, 0) > 1)
            ):
                external_cache.put(node_id, result)
            return result

        result = execute_node(self.root_node_id, task)

        return result

    def compute_full_node_signature(
        self, node_id: str, node_signatures: Dict[str, Hashable] = None
    ) -> Hashable:
        if node_signatures is None:
            node_signatures = {}

        if node_id in node_signatures:
            return node_signatures[node_id]

        node = self.get_node_by_id(node_id)
        if not node:
            return None

        if not node.inputs:
            sig = self._compute_leaf_signature(node)
            node_signatures[node_id] = sig
            return sig

        input_sigs = []
        for input_id in sorted(node.inputs):
            input_sig = self.compute_full_node_signature(input_id, node_signatures)
            input_sigs.append(input_sig)

        sig = self._compute_node_signature(node, tuple(input_sigs))
        node_signatures[node_id] = sig
        return sig

    def find_nodes_with_same_predecessors(
        self, target_node_id: str, other_dag: "RepresentationDag", other_node_id: str
    ) -> bool:
        target_sig = self.compute_full_node_signature(target_node_id)
        other_sig = other_dag.compute_full_node_signature(other_node_id)
        return target_sig == other_sig

    def get_leaf_node_id(self) -> str:
        for node in self.nodes:
            if not node.inputs:
                return node.node_id
        return None


def compose_dag_leaves(
    dag: RepresentationDag, leaf_dags: Dict[Tuple[Any, Any], RepresentationDag]
) -> RepresentationDag:
    """Replace indexed leaves with their complete source representation DAGs."""
    composed_nodes = []
    replacement_roots = {}

    for leaf_id in dag.get_leaf_nodes():
        leaf = dag.get_node_by_id(leaf_id)
        key = (leaf.modality_id, leaf.representation_index)
        source_dag = leaf_dags.get(key)
        if source_dag is None:
            raise KeyError(
                f"No source representation DAG found for multimodal leaf {key}"
            )

        id_map = {
            node.node_id: f"{leaf.node_id}__{node.node_id}" for node in source_dag.nodes
        }
        for source_node in source_dag.nodes:
            cloned = copy.deepcopy(source_node)
            cloned.node_id = id_map[source_node.node_id]
            cloned.inputs = [id_map[input_id] for input_id in source_node.inputs]
            composed_nodes.append(cloned)
        replacement_roots[leaf.node_id] = id_map[source_dag.root_node_id]

    internal_nodes = [node for node in dag.nodes if node.inputs]
    internal_ids = {node.node_id: f"fusion__{node.node_id}" for node in internal_nodes}
    for node in internal_nodes:
        cloned = copy.deepcopy(node)
        cloned.node_id = internal_ids[node.node_id]
        cloned.inputs = [
            (
                replacement_roots[input_id]
                if input_id in replacement_roots
                else internal_ids[input_id]
            )
            for input_id in node.inputs
        ]
        composed_nodes.append(cloned)

    root_node_id = (
        replacement_roots[dag.root_node_id]
        if dag.root_node_id in replacement_roots
        else internal_ids[dag.root_node_id]
    )
    composed = RepresentationDag(composed_nodes, root_node_id, dag_id=dag.dag_id)
    if not composed.validate():
        raise ValueError("Composed representation DAG is invalid")
    return composed


def _spec_safe(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_spec_safe(v) for v in value]
    if isinstance(value, dict):
        return {
            str(k): _spec_safe(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if hasattr(value, "item") and hasattr(value, "dtype"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, type):
        return value.__name__
    return type(value).__name__


def get_modality_by_id_and_instance_id(
    modalities: List[Modality], modality_id: int, instance_id: int
):
    counter = 0
    modality_per_id = {}
    for modality in modalities:
        if modality.modality_id not in modality_per_id:
            modality_per_id[modality.modality_id] = []
        modality_per_id[modality.modality_id].append(modality)
    if modality_id not in modality_per_id:
        return None
    if instance_id == -1 or len(modality_per_id[modality_id]) == 1:
        return modality_per_id[modality_id][0]
    else:
        return modality_per_id[modality_id][instance_id]


class RepresentationDAGBuilder:
    def __init__(self):
        self.nodes = []
        self.node_counter = 0
        self.dag_counter = 0

    def create_leaf_node(
        self, modality_id: str, representation_index: int = -1, operation=None
    ) -> str:
        if representation_index != -1:
            node_id = f"leaf_{modality_id}_{representation_index}"
        else:
            node_id = f"leaf_{get_node_id()}"
        node = RepresentationNode(
            node_id=node_id,
            inputs=[],
            operation=operation,
            modality_id=modality_id,
            representation_index=representation_index,
        )
        self.nodes.append(node)
        return node_id

    def create_operation_node(
        self, operation: Any, inputs: List[str], parameters: Dict[str, Any] = None
    ) -> str:
        node_id = f"op_{get_op_id()}"
        self.node_counter += 1
        node = RepresentationNode(
            node_id=node_id,
            inputs=inputs,
            operation=operation,
            parameters=parameters or {},
        )
        self.nodes.append(node)
        return node_id

    def build(self, root_node_id: str, dag_id: int = None) -> RepresentationDag:
        dag = RepresentationDag(
            nodes=copy.deepcopy(self.nodes),
            root_node_id=root_node_id,
            dag_id=dag_id if dag_id is not None else self.dag_counter + 1,
        )
        self.dag_counter += 1
        if not dag.validate():
            raise ValueError("Invalid DAG construction")
        return dag

    def get_node(self, node_id: str) -> Optional[RepresentationNode]:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        return None


def get_consumer_count(dags: List[RepresentationDag]) -> Dict[str, int]:
    consumer_count: Dict[str, int] = defaultdict(int)
    for dag in dags:
        for node in dag.nodes:
            for inp in node.inputs:
                consumer_count[inp] += 1
    return consumer_count


def _consumers_by_node(
    dag_group: List[RepresentationDag],
) -> Dict[str, set]:
    consumers: Dict[str, set] = defaultdict(set)
    for dag in dag_group:
        consumers[dag.root_node_id].add(None)
        for node in dag.nodes:
            for input_id in node.inputs:
                consumers[input_id].add(node.node_id)
    return consumers


def pushdown_aggregation(dag_group: List[RepresentationDag]) -> List[RepresentationDag]:
    consumers = _consumers_by_node(dag_group)
    changed = False
    for dag in dag_group:
        agg_nodes = [
            n
            for n in dag.nodes
            if n.operation and issubclass(n.operation, AggregatedRepresentation)
        ]
        for agg_node in agg_nodes:
            if len(agg_node.inputs) != 1:
                print(
                    f"Aggregation node {agg_node.node_id} has {len(agg_node.inputs)} inputs, skipping (SHOULD NOT HAPPEN)"
                )
                continue

            input_id = agg_node.inputs[0]
            input_node = dag.get_node_by_id(input_id)

            if not input_node or not input_node.operation:
                continue

            if not getattr(
                input_node.operation, "supports_aggregation_pushdown", False
            ):
                continue

            if consumers[input_id] != {agg_node.node_id}:
                continue

            aggregation_parameters = copy.deepcopy(agg_node.parameters)
            agg_node.operation = input_node.operation
            agg_node.inputs = list(input_node.inputs)
            agg_node.parameters = copy.deepcopy(input_node.parameters)
            agg_node.parameters["_pushdown_aggregation"] = aggregation_parameters
            changed = True

    if changed:
        for dag in dag_group:
            dag.nodes = dag.filter_connected_nodes(dag.nodes)

    return dag_group


class CSEAwareDAGBuilder:
    def __init__(self, algebra: Optional[AlgebraConfig] = None, tasks=None, leaves=()):
        self.algebra = algebra or AlgebraConfig()
        self.leaves = leaves
        self.algebra_stats = Counter()
        self._seen_ordered = set()
        self._seen_legacy = set()
        self.global_nodes: List[RepresentationNode] = []
        self.signature_to_node: Dict[Hashable, str] = {}
        self.node_to_signature: Dict[str, Hashable] = {}
        self.node_counter = 0
        self.dag_counter = 0
        self._dag_by_root: Dict[str, RepresentationDag] = {}

    def _compute_node_signature(
        self, operation: Any, inputs: List[str], parameters: Dict[str, Any] = None
    ) -> Hashable:
        input_sigs = tuple(self.node_to_signature[inp] for inp in inputs)
        op_cls = operation().name
        params_items = tuple(sorted((parameters or {}).items()))
        if self._may_reorder(operation, parameters):
            input_sigs = tuple(sorted(input_sigs, key=repr))
        return ("op", op_cls, params_items, input_sigs)

    def _may_reorder(self, operation: Any, parameters: Dict[str, Any]) -> bool:
        if not issubclass(operation, Fusion):
            return False
        return "comm" in operation.algebraic_laws(parameters or {})

    def _count_law_merges(self, signature: Hashable, inputs: List[str]):
        ip = tuple(self.node_to_signature[inp] for inp in inputs)
        ordered = signature[:3] + (ip,)
        legacy = signature[:3] + (tuple(sorted(ip, key=repr)),)
        if signature in self.signature_to_node:
            if ordered not in self._seen_ordered:
                self.algebra_stats["cse_merges_by_law"] += 1
        elif legacy in self._seen_legacy:
            self.algebra_stats["cse_unsafe_merges_prevented"] += 1
        self._seen_ordered.add(ordered)
        self._seen_legacy.add(legacy)

    def _compute_leaf_signature(
        self, modality_id: str, representation_index: int = -1
    ) -> Hashable:
        return ("leaf", modality_id, representation_index)

    def _get_or_create_node(
        self,
        operation: Any,
        inputs: List[str],
        modality_id: str = None,
        representation_index: int = None,
        parameters: Dict[str, Any] = None,
        is_leaf: bool = False,
    ) -> str:
        if is_leaf:
            signature = self._compute_leaf_signature(modality_id, representation_index)
        else:
            signature = self._compute_node_signature(operation, inputs, parameters)
            if self.algebra.cse_law_aware:
                self._count_law_merges(signature, inputs)

        try:
            if signature in self.signature_to_node:
                return self.signature_to_node[signature]
        except:
            pass

        if is_leaf:
            if representation_index != -1:
                node_id = f"leaf_{modality_id}_{representation_index}"
            else:
                node_id = f"leaf_{get_node_id()}"
        else:
            node_id = f"op_{get_op_id()}"
            self.node_counter += 1

        node = RepresentationNode(
            node_id=node_id,
            inputs=inputs,
            operation=operation,
            modality_id=modality_id,
            representation_index=representation_index,
            parameters=parameters or {},
            gpu_id=None,
        )

        self.global_nodes.append(node)
        self.signature_to_node[signature] = node_id
        self.node_to_signature[node_id] = signature

        return node_id

    def create_leaf_node(
        self, modality_id: str, representation_index: int = -1, operation=None
    ) -> str:
        return self._get_or_create_node(
            operation=operation,
            inputs=[],
            modality_id=modality_id,
            representation_index=representation_index,
            is_leaf=True,
        )

    def create_operation_node(
        self, operation: Any, inputs: List[str], parameters: Dict[str, Any] = None
    ):
        if explicit_prep_on(self.algebra):
            inputs = explicit_fusion_operands(
                self,
                operation,
                parameters,
                inputs,
                self._leaf_stats(),
                self.algebra,
            )
        return self._get_or_create_node(
            operation=operation, inputs=inputs, parameters=parameters, is_leaf=False
        )

    def build(self, root_node_id: str, dag_id: int = None) -> RepresentationDag:
        if dag_id is None:
            memoized = self._dag_by_root.get(root_node_id)
            if memoized is not None:
                return memoized

        dag = RepresentationDag(
            nodes=self.global_nodes,
            root_node_id=root_node_id,
            dag_id=dag_id if dag_id is not None else self.dag_counter + 1,
        )
        self.dag_counter += 1
        if not dag.validate():
            raise ValueError("Invalid DAG construction")
        if self.algebra.typecheck != "off":
            self._typecheck(dag)
        if explicit_prep_on(self.algebra):
            count_explicit_prep(self.algebra_stats, dag)

        if dag_id is None:
            self._dag_by_root[root_node_id] = dag
        return dag

    def _leaf_stats(self) -> Dict[Hashable, Any]:
        return {(m.modality_id, -1): getattr(m, "stats", None) for m in self.leaves}

    def _typecheck(self, dag: RepresentationDag) -> None:
        violations = typecheck(
            dag,
            {
                (m.modality_id, -1): getattr(m, "modality_type", None)
                for m in self.leaves
            },
            self._leaf_stats(),
        )
        errors = count_violations(self.algebra_stats, violations)
        if errors and self.algebra.typecheck == "strict":
            raise ValueError(f"Ill-typed plan: {errors}")

    def get_node(self, node_id: str) -> Optional[RepresentationNode]:
        for node in self.global_nodes:
            if node.node_id == node_id:
                return node
        return None


def group_dags_by_dependencies(
    dags: List[RepresentationDag],
) -> List[List[RepresentationDag]]:
    if not dags:
        return []

    unique_dags: List[RepresentationDag] = []
    seen_signatures: Set[Hashable] = set()

    for dag in dags:
        dag_sig = dag.compute_full_node_signature(dag.root_node_id)
        if dag_sig not in seen_signatures:
            seen_signatures.add(dag_sig)
            unique_dags.append(dag)

    dags = unique_dags
    dag_first_level_sets = []
    for dag in dags:
        first_level_nodes = dag.get_first_level_node_set()
        dag_first_level_sets.append(first_level_nodes)

    n = len(dags)
    parent = list(range(n))

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(x, y):
        root_x = find(x)
        root_y = find(y)
        if root_x != root_y:
            parent[root_y] = root_x

    for i in range(n):
        for j in range(i + 1, n):
            if dag_first_level_sets[i] & dag_first_level_sets[j]:
                union(i, j)

    groups: Dict[int, List[RepresentationDag]] = {}
    for i in range(n):
        root = find(i)
        if root not in groups:
            groups[root] = []
        groups[root].append(dags[i])

    return list(groups.values())


def dags_to_graphviz(
    dags: List[RepresentationDag],
    graph_name: str = "RepresentationDagGroup",
    rankdir: str = "BT",
    show_dag_roots: bool = True,
):
    try:
        from graphviz import Digraph
    except ImportError as exc:
        raise ImportError(
            "Graphviz visualization requires the 'graphviz' Python package. "
            "Install it with 'pip install graphviz' and ensure Graphviz "
            "binaries are available on your PATH."
        ) from exc

    graph = Digraph(name=graph_name)
    graph.attr(rankdir=rankdir)

    root_ids = {dag.root_node_id for dag in dags}
    rendered_nodes: Set[str] = set()
    rendered_edges: Set[Tuple[str, str]] = set()

    for dag_idx, dag in enumerate(dags):
        if show_dag_roots:
            dag_node_id = f"dag_{dag_idx}"
            graph.node(
                dag_node_id,
                label=f"DAG {dag_idx}\\nroot={dag.root_node_id}",
                shape="oval",
                style="dashed",
            )
            graph.edge(dag_node_id, dag.root_node_id, style="dashed")

        for node in dag.nodes:
            if node.node_id not in rendered_nodes:
                node_label = (
                    f"{node.node_id}\\n{dag._get_node_representation_label(node)}"
                )
                node_shape = "ellipse" if not node.inputs else "box"
                node_attributes = {"shape": node_shape}
                if node.node_id in root_ids:
                    node_attributes["style"] = "bold"
                graph.node(node.node_id, label=node_label, **node_attributes)
                rendered_nodes.add(node.node_id)

            for input_id in node.inputs:
                edge_key = (input_id, node.node_id)
                if edge_key not in rendered_edges:
                    graph.edge(input_id, node.node_id)
                    rendered_edges.add(edge_key)

    return graph


def render_dags_graphviz(
    dags: List[RepresentationDag],
    output_path: str,
    format: str = "png",
    view: bool = False,
    cleanup: bool = True,
) -> str:
    graph = dags_to_graphviz(dags)
    return graph.render(filename=output_path, format=format, view=view, cleanup=cleanup)
