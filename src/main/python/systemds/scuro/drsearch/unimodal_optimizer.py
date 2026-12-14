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
# Unless required by applicable law or agreed in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
#
# -------------------------------------------------------------
import copy
from collections import Counter
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from typing import List, Any, Optional, Dict
from functools import lru_cache
from weakref import WeakValueDictionary

from systemds.scuro.dataloader.base_loader import LazyFileSequence
from systemds.scuro.modality.type import ModalityType
from systemds.scuro.drsearch.node_executor import (
    NodeExecutor,
    ResultEntry,
    decoded_lazy_leaves,
)
from systemds.scuro.drsearch.node_scheduler import MemoryAwareNodeScheduler
from systemds.scuro.utils.memory_utility import gpu_memory_info, release_freed_heap
from systemds.scuro.drsearch.split_aware_evaluator import (
    SplitAwareDAGEvaluator,
    dag_requires_fitting,
)

from systemds.scuro.drsearch.test_set_evaluation import measure_inference_time
from systemds.scuro.drsearch.trial_result_cache import TrialNodeCache, TrialResultCache
from systemds.scuro.representations.representation import (
    FitRequirement,
    RepresentationStats,
)
from systemds.scuro.drsearch.ranking import rank_by_tradeoff, rank_by_robustness
from systemds.scuro.drsearch.objectives import (
    pareto_front,
    rank_by_pareto,
    retime_front,
    validate_objectives,
)
from systemds.scuro.drsearch.task import PerformanceMeasure
from systemds.scuro.representations.concatenation import Concatenation
from systemds.scuro.representations.hadamard import Hadamard
from systemds.scuro.representations.sum import Sum
from systemds.scuro.representations.average import Average
from systemds.scuro.representations.aggregated_representation import (
    AggregatedRepresentation,
)
from systemds.scuro.modality.modality import Modality
from systemds.scuro.drsearch.algebra import AlgebraConfig, canonical_signature
from systemds.scuro.drsearch.operator_registry import Registry
from systemds.scuro.representations.window_aggregation import WindowAggregation
from systemds.scuro.representations.lstm import LSTM
from systemds.scuro.utils.checkpointing import CheckpointManager
from systemds.scuro.drsearch.representation_dag import (
    RepresentationDag,
    RepresentationNode,
    CSEAwareDAGBuilder,
    pushdown_aggregation,
)
from bisect import bisect_left


def _fit_requirement(node):
    return getattr(node.operation, "fit_requirement", FitRequirement.NONE)


def _lowest_fitted_key(dag: RepresentationDag) -> str:
    keys = set()

    def visit(node_id):
        node = dag.get_node_by_id(node_id)
        below = [visit(input_id) for input_id in node.inputs]
        fitted = _fit_requirement(node) is not FitRequirement.NONE
        if fitted and not any(below):
            keys.add(repr(canonical_signature(dag, frozenset(), False, node_id)))
        return fitted or any(below)

    visit(dag.root_node_id)
    return repr(sorted(keys))


def _task_uses_gpu(task) -> bool:
    uses_gpu = getattr(task.model, "uses_gpu", None)
    if uses_gpu is not None:
        return bool(uses_gpu)
    device = getattr(task.model, "device", None)
    return str(getattr(device, "type", device) or "").startswith("cuda")


def _trains_representation(dags) -> bool:
    return any(
        _fit_requirement(node) is FitRequirement.SUPERVISED
        for dag in dags
        for node in dag.nodes
    )


def evaluate_fitted_dags(dags, modality, tasks) -> list:
    budget_gb = float(os.environ.get("SCURO_FITTED_DAG_CACHE_GB", "4"))
    store = TrialResultCache(int(budget_gb * 1024**3), min_compute_seconds=0)
    results = []
    for dag in dags:
        eval_dag, eval_modality, encode_time = UnimodalOptimizer._encode_below_lstm(
            dag, modality
        )
        release_freed_heap()
        supervised = any(
            _fit_requirement(node) is FitRequirement.SUPERVISED
            for node in eval_dag.nodes
        )
        for task_idx, task in enumerate(tasks):
            owner = task_idx if supervised else None
            signatures = {
                node.node_id: (
                    owner,
                    canonical_signature(eval_dag, frozenset(), False, node.node_id),
                )
                for node in eval_dag.nodes
                if node.inputs
            }
            saved = store.saved_seconds
            evaluation = SplitAwareDAGEvaluator(
                eval_dag,
                eval_modality,
                task,
                node_cache=TrialNodeCache(store, signatures),
                share_fitted=True,
            ).evaluate()
            evaluation.representation_time += encode_time + store.saved_seconds - saved
            timing = dict(getattr(task, "last_run_timing", {}))
            results.append((dag.dag_id, task_idx, evaluation, timing))
    return results


_FIT_PHASE_FACTOR = 6
_ENCODE_PHASE_MARGIN = 1.2
_GPU_USABLE_FRACTION = float(os.environ.get("SCURO_GPU_USABLE_FRACTION", "0.9"))


def _fitted_dag_cache_bytes() -> int:
    return int(float(os.environ.get("SCURO_FITTED_DAG_CACHE_GB", "4")) * 1024**3)


def _encodes_below_lstm(dag: RepresentationDag) -> bool:
    root = dag.get_node_by_id(dag.root_node_id)
    if root.operation is not LSTM:
        return False
    return not dag_requires_fitting(RepresentationDag(dag.nodes, root.inputs[0]))


def estimate_fitted_dag_memory(
    dag: RepresentationDag,
    modality,
    tasks,
    task_dags: List[RepresentationDag],
) -> Dict[str, int]:
    scheduler = MemoryAwareNodeScheduler(task_dags, [modality], tasks, float("inf"))
    resources = scheduler.node_resources
    leaves = scheduler.leaves
    tasks_ids = scheduler.roots
    leaf_bytes = sum(int(resources[leaf][0]) for leaf in leaves)

    def output_bytes(node_id: str) -> int:
        if node_id in leaves:
            return 0
        return MemoryAwareNodeScheduler._stats_to_bytes(
            scheduler.node_stats.get(node_id)
        )

    task_peak = max((int(resources[n][0]) for n in tasks_ids), default=0)
    violation = _fitted_input_violation(scheduler)
    gpu_peak = max(
        (int(resources[n][1]) for n in scheduler.mapping if n not in leaves),
        default=0,
    )

    root = dag.get_node_by_id(dag.root_node_id)
    if _encodes_below_lstm(dag):

        def chain_peak(node_id: str) -> tuple:
            node = scheduler.mapping[node_id]
            if not node.inputs:
                return 0, 0
            held, peak = 0, 0
            for input_id in node.inputs:
                input_peak, input_out = chain_peak(input_id)
                peak = max(peak, held + input_peak)
                held += input_out
            out = output_bytes(node_id)
            peak = max(peak, int(resources[node_id][0]), held + out)
            return peak, out

        encode_peak, encoded = chain_peak(root.inputs[0])
        encode_peak = int(_ENCODE_PHASE_MARGIN * encode_peak)
        lstm_own = max(0, int(resources[root.node_id][0]) - encoded)
        fit_peak = _FIT_PHASE_FACTOR * encoded + lstm_own + task_peak
        cpu_peak = leaf_bytes + max(encode_peak, fit_peak)
        return {
            "cpu_peak_bytes": int(cpu_peak),
            "gpu_peak_bytes": int(gpu_peak),
            "encode_peak_bytes": int(encode_peak),
            "fit_peak_bytes": int(fit_peak),
            "input_violation": violation,
        }
    else:
        representation_ids = [
            n for n in scheduler.mapping if n not in leaves and n not in tasks_ids
        ]
        live = sum(output_bytes(n) for n in representation_ids)
        transient = max(
            (int(resources[n][0]) for n in scheduler.mapping if n not in leaves),
            default=0,
        )
        fit_input = 0
        for node_id in representation_ids:
            node = scheduler.mapping[node_id]
            if _fit_requirement(node) is FitRequirement.NONE:
                continue
            fit_input += 2 * sum(
                output_bytes(p) if p not in leaves else int(resources[p][0])
                for p in node.inputs
            )
        cpu_peak = leaf_bytes + live + transient + fit_input
    return {
        "cpu_peak_bytes": int(cpu_peak),
        "gpu_peak_bytes": int(gpu_peak),
        "input_violation": violation,
    }


def _fitted_input_violation(scheduler) -> Optional[str]:
    for node_id in scheduler.topo_order:
        node = scheduler.mapping[node_id]
        if not node.inputs or _fit_requirement(node) is FitRequirement.NONE:
            continue
        operation = node.operation(params=node.parameters)
        check = getattr(operation, "input_size_violation", None)
        if not callable(check):
            continue
        stats = [scheduler.node_stats.get(input_id) for input_id in node.inputs]
        if any(s is None for s in stats):
            continue
        reason = check(stats[0] if len(stats) == 1 else stats)
        if reason:
            return reason
    return None


def _drop_infeasible_fitted_dags(dags, memory, modality) -> list:
    feasible = []
    for dag in dags:
        reason = memory[dag.dag_id].get("input_violation")
        if reason:
            print(
                f"[unimodal] WARNING: modality {modality.modality_id} skips fitted "
                f"DAG {dag.dag_id}: {reason}",
                flush=True,
            )
            continue
        feasible.append(dag)
    dags = feasible
    largest = max((int(info["total_b"]) for info in gpu_memory_info()), default=0)
    if largest <= 0:
        return list(dags)
    usable = int(largest * _GPU_USABLE_FRACTION)
    kept = []
    for dag in dags:
        need = memory[dag.dag_id]["gpu_peak_bytes"]
        if need > usable:
            print(
                f"[unimodal] WARNING: modality {modality.modality_id} skips fitted "
                f"DAG {dag.dag_id}: its model needs about {need / 1024**3:.1f} GB "
                f"of GPU memory per training batch, more than the usable "
                f"{usable / 1024**3:.1f} GB of the largest GPU",
                flush=True,
            )
            continue
        kept.append(dag)
    return kept


class UnimodalOptimizer:
    def __init__(
        self,
        modalities,
        tasks,
        debug=True,
        save_all_results=False,
        result_path=None,
        k=2,
        metric_name="accuracy",
        objectives=None,
        checkpoint_every: Optional[int] = 1,
        resume: bool = False,
        max_num_workers: int = -1,
        enable_checkpointing: bool = False,
        window_combination_chains: int = 1,
        algebra: Optional[AlgebraConfig] = None,
        # Alignment graph integration (not enabled yet): representations built
        # here would be registered in the graph so that they inherit their
        # modality's alignments.
        # alignment_graph=None,
    ):
        # self.alignment_graph = alignment_graph
        self._node_stats: Dict[str, Any] = {}
        self.pruned = []
        self.window_combination_chains = window_combination_chains
        self.algebra = algebra or AlgebraConfig()
        self.algebra_stats = Counter()
        self.enable_checkpointing = enable_checkpointing
        self.modalities = modalities
        self.tasks = tasks
        self.modality_ids = [modality.modality_id for modality in modalities]
        self.save_all_results = save_all_results
        self.result_path = result_path
        self.k = k
        self.metric_name = metric_name
        self.checkpoint_every = checkpoint_every
        self.resume = resume
        self.max_num_workers = max_num_workers
        self._persistent_worker_pool = None
        self._reuse_worker_pool = False
        self._checkpoint_manager = CheckpointManager(
            self.result_path or ".",
            "unimodal_checkpoint_",
            checkpoint_every=self.checkpoint_every,
            resume=self.resume,
        )
        # TODO: check if we should make this a local variable (might keep unnecessary memory usage)
        self.builders = {
            modality.modality_id: CSEAwareDAGBuilder(self.algebra, tasks, [modality])
            for modality in modalities
        }

        self.debug = debug
        self._search_start = time.perf_counter()
        self._search_start_unix = time.time()

        self.operator_registry = Registry()
        self.operator_performance = UnimodalResults(
            modalities, tasks, debug, True, k, self.metric_name, objectives=objectives
        )
        self._tasks_require_same_dims = True
        self.expected_dimensions = tasks[0].expected_dim

        for i in range(1, len(tasks)):
            self.expected_dimensions = tasks[i].expected_dim
            if tasks[i - 1].expected_dim != tasks[i].expected_dim:
                self._tasks_require_same_dims = False

        # self._combination_operators = [Concatenation(), Hadamard(), Sum(), Average()]
        self._combination_operators = [Concatenation()]

    @lru_cache(maxsize=128)
    def _get_modality_operators(self, modality_type):
        return self.operator_registry.get_representations(modality_type)

    @lru_cache(maxsize=128)
    def _get_not_self_contained_reps(self, modality_type):
        return self.operator_registry.get_not_self_contained_representations(
            modality_type
        )

    @lru_cache(maxsize=32)
    def _get_context_operators(self, modality_type):
        return self.operator_registry.get_context_operators(modality_type)

    @lru_cache(maxsize=32)
    def _get_dimensionality_reduction_operators(self, modality_type):
        return self.operator_registry.get_dimensionality_reduction_operators(
            modality_type
        )

    def store_results(self, file_name=None):
        if file_name is None:
            import time

            timestr = time.strftime("%Y%m%d-%H%M%S")
            file_name = "unimodal_optimizer" + timestr + ".pkl"

        file_name = f"{self.result_path}/{file_name}"
        with open(file_name, "wb") as f:
            pickle.dump(self.operator_performance.results, f)

        stats_file_name = file_name.replace(".pkl", "_exec_stats.pkl")
        if stats_file_name == file_name:
            stats_file_name = file_name + "_exec_stats.pkl"
        with open(stats_file_name, "wb") as f:
            pickle.dump(
                {
                    "worker_stats": self.operator_performance.worker_stats,
                    "node_stats": self.operator_performance.node_stats,
                    "reuse_stats": self.operator_performance.reuse_stats,
                    "wall_clock_s": self.operator_performance.wall_clock_s,
                    "search_start_unix": self._search_start_unix,
                    "max_num_workers": self.max_num_workers,
                },
                f,
            )

    def store_cache(self, file_name=None):
        if file_name is None:
            import time

            timestr = time.strftime("%Y%m%d-%H%M%S")
            file_name = "unimodal_optimizer_cache" + timestr + ".pkl"

        file_name = f"{self.result_path}/{file_name}"
        with open(file_name, "wb") as f:
            pickle.dump(self.operator_performance.cache, f)

    def load_results(self, file_name):
        with open(file_name, "rb") as f:
            self.operator_performance.results = pickle.load(f)

    def load_cache(self):
        for modality in self.modalities:
            for task in self.tasks:
                self.operator_performance.cache[modality.modality_id][
                    task.model.name
                ] = []
                with open(
                    f"{modality.modality_id}_{task.model.name}_cache.pkl", "rb"
                ) as f:
                    cache = pickle.load(f)
                    for c in cache:
                        self.operator_performance.cache[modality.modality_id][
                            task.model.name
                        ].append(c)

    def _count_results(self, results) -> int:
        count = 0
        for modality_id in results:
            for task_name in results[modality_id]:
                count += len(results[modality_id][task_name])
        return count

    def _count_results_by_modality(self, results) -> Dict[Any, int]:
        counts = {}
        for modality_id in results:
            counts[modality_id] = len(
                results[modality_id][list(results[modality_id].keys())[0]]
            )

        return counts

    def _skip_for_modality(self, modality_id) -> int:
        return int(self._checkpoint_manager.skip_remaining_by_key.get(modality_id, 0))

    def resume_from_checkpoint(self):
        loaded = self._checkpoint_manager.resume_from_checkpoint(
            "eval_count_by_modality", self._count_results_by_modality
        )
        if loaded:
            results, _, _ = loaded
            self.operator_performance.results = results

    def optimize_parallel(self, n_workers=None):
        if self.resume:
            self.resume_from_checkpoint()
            # TODO: check which modalities have been processed and skip the ones that have been processed

        if n_workers is None:
            n_workers = min(len(self.modalities), mp.cpu_count())

        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as executor:
            future_to_modality = {
                executor.submit(
                    self._process_modality,
                    modality,
                    self._skip_for_modality(modality.modality_id),
                    scheduler=None,
                ): modality
                for modality in self.modalities
            }

            for future in as_completed(future_to_modality):
                modality = future_to_modality[future]
                try:
                    results = future.result()
                    self._merge_results(results)
                    new_count = self._count_results(results.results)
                    self._checkpoint_manager.increment(modality.modality_id, new_count)
                    self._checkpoint_manager.checkpoint_if_due(
                        self.operator_performance.results,
                    )
                except Exception as e:
                    print(
                        f"Error processing modality {modality.modality_id}: {e}",
                        file=sys.stderr,
                    )
                    import traceback

                    traceback.print_exc()
                    self._checkpoint_manager.save_checkpoint(
                        self.operator_performance.results,
                        {},
                    )
                    continue

    def optimize(self):
        self._reuse_worker_pool = True
        try:
            return self._optimize_modalities()
        finally:
            if self._persistent_worker_pool is not None:
                self._persistent_worker_pool.shutdown()
                self._persistent_worker_pool = None
            self._reuse_worker_pool = False

    def _optimize_modalities(self):
        if self.resume:
            self.resume_from_checkpoint()

        for modality in self.modalities:
            try:
                local_result, execution_time = self._process_modality(
                    modality,
                    (
                        self._skip_for_modality(modality.modality_id)
                        if self.resume
                        else 0
                    ),
                )
                self._merge_results(local_result)
                new_count = self._count_results(local_result.results)
                if self.enable_checkpointing:
                    self._checkpoint_manager.increment(modality.modality_id, new_count)
                    self._checkpoint_manager.checkpoint_if_due(
                        self.operator_performance.results
                    )
                if self.save_all_results:
                    self.store_results(f"{modality.modality_id}_unimodal_results.pkl")
            except Exception as e:
                print(
                    f"Error processing modality {modality.modality_id}: {e}",
                    file=sys.stderr,
                )
                import traceback

                traceback.print_exc()
                if self.enable_checkpointing:
                    self._checkpoint_manager.save_checkpoint(
                        self.operator_performance.results, {}
                    )
                raise
        return execution_time

    def _expand_dags_with_task_roots(
        self, dags: List[RepresentationDag]
    ) -> List[RepresentationDag]:
        expanded_dags: List[RepresentationDag] = []

        for dag in dags:
            dag = copy.deepcopy(dag)
            root_node = dag.get_node_by_id(dag.root_node_id)
            if root_node and root_node.operation == AggregatedRepresentation:
                aggregation = root_node
                dag.nodes = [n for n in dag.nodes if n.node_id != root_node.node_id]
                root_id = aggregation.inputs[0]
                dag.root_node_id = root_id
            else:
                aggregation = None
                root_id = dag.root_node_id
            for task_idx, _ in enumerate(self.tasks):
                task_node_id = f"task_{root_id}_{task_idx}"

                task_node = RepresentationNode(
                    node_id=task_node_id,
                    operation=None,
                    inputs=[root_id],
                    parameters={
                        "_node_kind": "task",
                        "_task_idx": task_idx,
                        "_dag_root_id": root_id,
                    },
                    aggregation=aggregation,
                )

                task_root_dag = RepresentationDag(
                    nodes=[*dag.nodes, task_node],
                    root_node_id=task_node_id,
                    dag_id=dag.dag_id,
                )
                expanded_dags.append(task_root_dag)
        return expanded_dags

    def _process_modality(self, modality, skip_remaining: int = 0, scheduler=None):
        local_results = UnimodalResults(
            [modality],
            self.tasks,
            debug=False,
            store_cache=False,
            metric_name=self.metric_name,
        )

        dags, dags_with_pushdown, expanded_dags_with_task_roots = (
            self._build_execution_dags_for_modality(modality, skip_remaining)
        )

        start_time = time.perf_counter()
        fitted_dags = [dag for dag in dags_with_pushdown if dag_requires_fitting(dag)]
        stateless_dag_ids = {
            dag.dag_id for dag in dags_with_pushdown if not dag_requires_fitting(dag)
        }
        stateless_task_dags = [
            dag
            for dag in expanded_dags_with_task_roots
            if dag.dag_id in stateless_dag_ids
        ]

        task_results = []
        statistics = {"worker_stats": {}, "node_stats": {}, "reuse": {}}
        split_jobs = []
        split_job_memory = []
        if fitted_dags:
            SplitAwareDAGEvaluator.materialize(modality)
            memory = {
                dag.dag_id: estimate_fitted_dag_memory(
                    dag, modality, self.tasks, self._expand_dags_with_task_roots([dag])
                )
                for dag in fitted_dags
            }
            groups = {}
            for dag in _drop_infeasible_fitted_dags(fitted_dags, memory, modality):
                groups.setdefault(_lowest_fitted_key(dag), []).append(dag)
            tasks_use_gpu = any(_task_uses_gpu(task) for task in self.tasks)
            split_jobs = [
                (
                    (group, modality, self.tasks),
                    tasks_use_gpu or _trains_representation(group),
                )
                for group in groups.values()
            ]
            split_job_memory = [
                max(memory[dag.dag_id]["cpu_peak_bytes"] for dag in group)
                + _fitted_dag_cache_bytes()
                for group in groups.values()
            ]

        split_results = []
        if stateless_task_dags or split_jobs:
            node_executor = NodeExecutor(
                stateless_task_dags,
                [modality],
                self.tasks,
                max_num_workers=self.max_num_workers,
                result_path=self.result_path,
                enable_checkpointing=self.enable_checkpointing,
                worker_pool=self._persistent_worker_pool,
                search_start=self._search_start,
                split_jobs=split_jobs,
                split_job_memory=split_job_memory,
            )
            if self._reuse_worker_pool and self._persistent_worker_pool is None:
                self._persistent_worker_pool = node_executor.detach_worker_pool()
            exec_out = node_executor.run()
            task_results.extend(exec_out["task_results"])
            statistics = exec_out["statistics"]
            split_results = exec_out["split_results"]
            reuse = statistics.get("reuse", {})
            planned = reuse.get("planned_task_nodes", 0)
            completed = reuse.get("completed_task_nodes", planned)
            if reuse.get("deadlock") or completed < planned:
                print(
                    f"[unimodal] WARNING: modality {modality.modality_id} "
                    f"evaluated {completed} of {planned} planned task nodes; "
                    f"deadlock={reuse.get('deadlock')} "
                    f"reason={reuse.get('deadlock_reason')}",
                    flush=True,
                )

        if fitted_dags:
            fitted_task_dags = self._expand_dags_with_task_roots(fitted_dags)
            evaluations = {}
            for (payload, _), result in zip(split_jobs, split_results):
                if isinstance(result, list):
                    for dag_id, task_idx, evaluation, timing in result:
                        evaluations[dag_id, task_idx] = evaluation, timing
                else:
                    print(
                        f"[unimodal] WARNING: modality {modality.modality_id} "
                        f"fitted DAGs {[dag.dag_id for dag in payload[0]]} "
                        f"failed: {result}",
                        flush=True,
                    )
            for dag in fitted_dags:
                for task_idx, task in enumerate(self.tasks):
                    if (dag.dag_id, task_idx) not in evaluations:
                        continue
                    evaluation, timing = evaluations[dag.dag_id, task_idx]
                    result_dag = next(
                        task_dag
                        for task_dag in fitted_task_dags
                        if task_dag.dag_id == dag.dag_id
                        and task_dag.nodes[-1].parameters.get("_task_idx") == task_idx
                    )
                    task_results.append(
                        ResultEntry(
                            train_score=evaluation.scores[0].average_scores,
                            val_score=evaluation.scores[1].average_scores,
                            test_score=evaluation.scores[2].average_scores,
                            train_fold_scores=evaluation.scores[0].fold_scores(),
                            val_fold_scores=evaluation.scores[1].fold_scores(),
                            test_fold_scores=evaluation.scores[2].fold_scores(),
                            train_score_stds=evaluation.scores[0].score_stds(),
                            val_score_stds=evaluation.scores[1].score_stds(),
                            test_score_stds=evaluation.scores[2].score_stds(),
                            task_timing=timing,
                            representation_time=evaluation.representation_time,
                            task_time=evaluation.task_time,
                            dag=result_dag,
                        )
                    )

        end_time = time.perf_counter()

        for task_result in task_results:
            local_results.add_task_result(task_result, dags)

        local_results.add_worker_stat(statistics["worker_stats"], modality.modality_id)
        local_results.add_node_stat(statistics["node_stats"], modality.modality_id)
        local_results.add_reuse_stat(statistics.get("reuse", {}), modality.modality_id)
        local_results.wall_clock_s[modality.modality_id] = end_time - start_time

        if self.save_all_results:
            timestr = time.strftime("%Y%m%d-%H%M%S")
            file_name = f"{modality.modality_id}_unimodal_results_{timestr}.pkl"
            with open(file_name, "wb") as f:
                pickle.dump(local_results.results, f)

        return local_results, end_time - start_time

    def _window_input_stats(self, modality: Modality, window_length: int):
        modality_stats = modality.get_output_stats()
        return RepresentationStats(
            modality_stats.num_instances,
            (int(window_length),),
            output_shape_is_known=modality_stats.output_shape_is_known,
            dtype=getattr(modality_stats, "dtype", None),
            sampling_rate=getattr(modality_stats, "sampling_rate", None),
        )

    @staticmethod
    def _effective_window_length(context_operator, window_size, num_window, signal_len):
        if context_operator.granularity_kind == "count":
            return max(1, int(math.ceil(signal_len / max(1, int(num_window)))))
        if context_operator.granularity_kind == "fixed":
            return max(1, int(signal_len))
        return max(1, int(window_size))

    def _build_execution_dags_for_modality(
        self, modality: Modality, skip_remaining: int = 0
    ) -> tuple:
        modality_specific_operators = self._get_modality_operators(
            modality.modality_type
        )
        self._node_stats = {}
        dags = []
        for operator in modality_specific_operators:
            dags.extend(self._build_modality_dag(modality, operator()))

        if (
            modality.modality_type == ModalityType.TIMESERIES
            or modality.modality_type == ModalityType.AUDIO
            or modality.modality_type == ModalityType.PHYSIOLOGICAL
        ):
            dags.extend(
                self.temporal_context_operators(
                    modality,
                    self.builders[modality.modality_id],
                    dags[0].get_leaf_node_id(),
                )
            )

        dags = self.add_aggregation_operator(self.builders[modality.modality_id], dags)

        built = len(dags)
        if skip_remaining > 0:
            dags = dags[skip_remaining:]
        print(
            f"[resume] modality {modality.modality_id}: built {built} dag(s), "
            f"skip {skip_remaining}, executing {len(dags)}",
            flush=True,
        )

        dags_with_pushdown = pushdown_aggregation(dags)
        expanded_dags_with_task_roots = self._expand_dags_with_task_roots(
            dags_with_pushdown
        )
        return dags, dags_with_pushdown, expanded_dags_with_task_roots

    def _merge_results(self, local_results):
        for modality_id in local_results.results:
            for task_name in local_results.results[modality_id]:
                self.operator_performance.results[modality_id][task_name].extend(
                    local_results.results[modality_id][task_name]
                )
                self.operator_performance.add_worker_stat(
                    local_results.worker_stats[modality_id], modality_id
                )
                self.operator_performance.add_node_stat(
                    local_results.node_stats[modality_id], modality_id
                )
                self.operator_performance.add_reuse_stat(
                    local_results.reuse_stats.get(modality_id, {}), modality_id
                )
                self.operator_performance.wall_clock_s[modality_id] = (
                    local_results.wall_clock_s.get(modality_id, 0.0)
                )

    def add_dimensionality_reduction_operators(self, builder, current_node_id, rep_dag):
        dags = []
        rep_operation = builder.get_node(current_node_id).operation
        modality_type = rep_operation().output_modality_type

        if modality_type is not ModalityType.EMBEDDING:
            return None

        dimensionality_reduction_operators = (
            self._get_dimensionality_reduction_operators(modality_type)
        )

        if self._dag_output_has_time_axis(rep_dag):
            for dimensionality_reduction_op in dimensionality_reduction_operators:
                self.pruned.append(
                    {
                        "operation": dimensionality_reduction_op.__name__,
                        "input": rep_operation.__name__,
                        "reason": (
                            "representation output is a sequence; dimensionality "
                            "reduction only applies to rank-1 vectors"
                        ),
                    }
                )
            return None

        for dimensionality_reduction_op in dimensionality_reduction_operators:
            dimensionality_reduction_node_id = builder.create_operation_node(
                dimensionality_reduction_op,
                [current_node_id],
                dimensionality_reduction_op().get_current_parameters(),
            )
            dags.append(builder.build(dimensionality_reduction_node_id))
        return dags

    def _build_modality_dag(
        self, modality: Modality, operator: Any
    ) -> List[RepresentationDag]:
        dags = []
        builder = self.builders[modality.modality_id]
        leaf_id = builder.create_leaf_node(modality.modality_id)

        rep_node_id = builder.create_operation_node(
            operator.__class__, [leaf_id], operator.get_current_parameters()
        )
        # Alignment graph integration (not enabled yet). Note that
        # optimize_parallel() builds DAGs in spawned worker processes, so the
        # registrations have to be returned with the results and applied in
        # the parent process.
        # if self.alignment_graph is not None:
        #     self.alignment_graph.register_new_representation(
        #         modality.modality_id, rep_node_id
        #     )
        current_node_id = rep_node_id
        rep_dag = builder.build(current_node_id)
        requires_dimensionality_reduction = getattr(
            operator, "requires_dimensionality_reduction", False
        )
        if not requires_dimensionality_reduction:
            dags.append(rep_dag)

        dimensionality_reduction_dags = self.add_dimensionality_reduction_operators(
            builder, current_node_id, rep_dag
        )
        if dimensionality_reduction_dags is not None:
            dags.extend(dimensionality_reduction_dags)

        if operator.needs_context_for(modality.modality_type):
            context_operators = self._get_context_operators(modality.modality_type)
            for context_op in context_operators:
                if operator.initial_context_length is not None:
                    context_length = operator.initial_context_length

                    context_node_id = builder.create_operation_node(
                        context_op,
                        [leaf_id],
                        context_op(context_length).get_current_parameters(),
                    )
                else:
                    context_node_id = builder.create_operation_node(
                        context_op,
                        [leaf_id],
                        context_op().get_current_parameters(),
                    )

                context_rep_node_id = builder.create_operation_node(
                    operator.__class__,
                    [context_node_id],
                    operator.get_current_parameters(),
                )

                agg_operator = AggregatedRepresentation(
                    target_dimensions=1, aggregate_leading=True
                )
                context_agg_node_id = builder.create_operation_node(
                    agg_operator.__class__,
                    [context_rep_node_id],
                    agg_operator.get_current_parameters(),
                )

                dags.append(builder.build(context_agg_node_id))

        if not operator.self_contained:
            not_self_contained_reps = self._get_not_self_contained_reps(
                modality.modality_type
            )
            not_self_contained_reps = [
                rep for rep in not_self_contained_reps if rep != operator.__class__
            ]
            chain_tips = {
                combination.__class__: current_node_id
                for combination in self._combination_operators
            }

            for rep in not_self_contained_reps:
                other_rep_id = builder.create_operation_node(
                    rep, [leaf_id], rep().get_current_parameters()
                )
                for combination in self._combination_operators:
                    combine_id = builder.create_operation_node(
                        combination.__class__,
                        [chain_tips[combination.__class__], other_rep_id],
                        combination.get_current_parameters(),
                    )
                    chain_tips[combination.__class__] = combine_id
                    rep_dag = builder.build(combine_id)
                    dags.append(rep_dag)
                    if modality.modality_type in [
                        ModalityType.EMBEDDING,
                        ModalityType.IMAGE,
                        ModalityType.AUDIO,
                    ]:
                        dags.extend(
                            self.default_context_operators(
                                modality, builder, leaf_id, rep_dag, False
                            )
                        )

        if not requires_dimensionality_reduction and rep_dag.nodes[
            -1
        ].operation().output_modality_type in [ModalityType.EMBEDDING]:
            dags.extend(
                self.default_context_operators(
                    modality, builder, leaf_id, rep_dag, True
                )
            )

        return dags

    def _node_output_stats(self, dag: RepresentationDag) -> Dict[str, Any]:
        stats = self._node_stats
        for modality in self.modalities:
            if modality.modality_id == dag.nodes[0].modality_id:
                stats.setdefault(dag.nodes[0].node_id, modality.stats)
                break
        for node in dag.nodes[1:]:
            if node.node_id in stats or node.operation is None:
                continue
            previous_stats = [
                stats.get(input_node_id, None) for input_node_id in node.inputs
            ]
            stats[node.node_id] = node.operation(
                params=node.parameters
            ).get_output_stats(
                previous_stats if len(previous_stats) > 1 else previous_stats[0]
            )

        return stats

    def _dag_output_length(self, dag: RepresentationDag) -> Optional[int]:
        stats = self._node_output_stats(dag).get(dag.root_node_id, None)
        output_shape = getattr(stats, "output_shape", None)
        if not output_shape:
            return None
        return int(output_shape[0])

    def _dag_output_has_time_axis(self, dag: RepresentationDag) -> bool:
        stats = self._node_output_stats(dag).get(dag.root_node_id, None)
        output_shape = getattr(stats, "output_shape", None)
        return output_shape is not None and len(output_shape) >= 2

    def _aggregation_needed(self, dag: RepresentationDag) -> bool:
        return len(self._node_output_stats(dag)[dag.root_node_id].output_shape) > 1

    def _is_vector_sequence(self, dag: RepresentationDag) -> bool:
        return len(self._node_output_stats(dag)[dag.root_node_id].output_shape) == 2

    def add_aggregation_operator(self, builder, dags):
        aggregate = self._tasks_require_same_dims and self.expected_dimensions == 1
        new_dags = []
        for dag in dags:
            if aggregate and self._aggregation_needed(dag):
                agg_op = AggregatedRepresentation(
                    target_dimensions=self.expected_dimensions,
                    aggregate_leading=True,
                )
                agg_node_id = builder.create_operation_node(
                    agg_op.__class__,
                    [dag.root_node_id],
                    agg_op.get_current_parameters(),
                )
                new_dags.append(builder.build(agg_node_id, dag.dag_id))
            else:
                new_dags.append(dag)
            if self._is_vector_sequence(dag):
                new_dags.append(self._lstm_aggregation(builder, dag.root_node_id))
        return new_dags

    @staticmethod
    def _lstm_aggregation(builder, node_id):
        lstm_node_id = builder.create_operation_node(
            LSTM, [node_id], LSTM().get_current_parameters()
        )
        return builder.build(lstm_node_id)

    @staticmethod
    def _encode_below_lstm(dag, modality):
        root = dag.get_node_by_id(dag.root_node_id)
        below = RepresentationDag(dag.nodes, root.inputs[0])
        if root.operation is not LSTM or dag_requires_fitting(below):
            return dag, modality, 0.0
        start = time.perf_counter()
        encoded = below.execute([modality])
        leaf = RepresentationNode("lstm_input", None, [], modality.modality_id)
        lstm = copy.copy(root)
        lstm.inputs = [leaf.node_id]
        dag = RepresentationDag([leaf, lstm], lstm.node_id, dag.dag_id)
        return dag, encoded, time.perf_counter() - start

    def default_context_operators(
        self, modality, builder, leaf_id, rep_dag, apply_context_to_leaf=False
    ):
        dags = []
        if apply_context_to_leaf:
            if (
                modality.modality_type != ModalityType.TEXT
                and modality.modality_type != ModalityType.VIDEO
                and modality.modality_type != ModalityType.IMAGE
            ):
                context_operators = self._get_context_operators(modality.modality_type)
                if self._leaf_is_vector(modality):
                    for context_op in context_operators:
                        self.pruned.append(
                            {
                                "operation": context_op.__name__,
                                "input": "leaf",
                                "reason": (
                                    "leaf is a rank-1 feature vector "
                                    "with no time axis to window over"
                                ),
                            }
                        )
                    context_operators = []
                for context_op in context_operators:
                    context_node_id = builder.create_operation_node(
                        context_op,
                        [leaf_id],
                        context_op().get_current_parameters(),
                    )
                    dags.append(builder.build(context_node_id))

        if self._representations_keep_time_axis(modality.modality_type):
            rep_root = rep_dag.get_node_by_id(rep_dag.root_node_id)
            context_operators = self._get_context_operators(
                rep_root.operation().output_modality_type
            )
            if not self._dag_output_has_time_axis(rep_dag):
                for context_op in context_operators:
                    self.pruned.append(
                        {
                            "operation": context_op.__name__,
                            "input": rep_root.operation.__name__,
                            "reason": (
                                "representation output is a rank-1 feature "
                                "vector with no time axis to window over"
                            ),
                        }
                    )
                return dags
            output_length = self._dag_output_length(rep_dag)
            for context_op in context_operators:
                context_operator_instance = context_op()
                if not self._size_context_operator(
                    context_operator_instance, output_length
                ):
                    continue
                context_node_id = builder.create_operation_node(
                    context_op,
                    [rep_root.node_id],
                    context_operator_instance.get_current_parameters(),
                )
                dags.append(builder.build(context_node_id))

        return dags

    @staticmethod
    def _leaf_is_vector(modality) -> bool:
        stats = getattr(modality, "stats", None)
        shape = getattr(stats, "output_shape", None)
        return (
            shape is not None
            and len(shape) == 1
            and getattr(stats, "max_length", None) is None
        )

    def _size_context_operator(self, context_operator_instance, output_length) -> bool:
        parameter = getattr(context_operator_instance, "granularity_parameter", None)
        kind = getattr(context_operator_instance, "granularity_kind", None)
        if parameter is None or kind not in ("length", "count"):
            return True
        if output_length is None or output_length < 4:
            return False
        current = int(getattr(context_operator_instance, parameter))
        setattr(
            context_operator_instance,
            parameter,
            max(2, min(current, output_length // 2)),
        )
        return True

    @staticmethod
    def _representations_keep_time_axis(modality_type) -> bool:
        return modality_type not in (
            ModalityType.TIMESERIES,
            ModalityType.PHYSIOLOGICAL,
        )

    def temporal_context_operators(self, modality, builder, leaf_id):
        aggregators = self.operator_registry.get_context_representations(
            modality.modality_type
        )
        context_operators = self._get_context_operators(modality.modality_type)
        window_lengths, num_windows = (
            self.operator_registry.get_context_lenghts_for_modality(
                modality.modality_type, modality.stats
            )
        )
        if not window_lengths:
            for context_operator in context_operators:
                self.pruned.append(
                    {
                        "operation": context_operator.__name__,
                        "reason": ("no configured window length fits the input signal"),
                    }
                )
            return []
        dags = []
        for context_operator in context_operators:
            granularities = (
                [(None, None)]
                if getattr(context_operator, "granularity_kind", None) == "fixed"
                else list(zip(window_lengths, num_windows))
            )
            for window_size, num_window in granularities:
                window_node_ids = []
                for agg in aggregators:
                    aggregation_instance = agg()
                    effective_length = self._effective_window_length(
                        context_operator(),
                        window_size,
                        num_window,
                        modality.stats.max_length,
                    )
                    input_stats = self._window_input_stats(modality, effective_length)
                    for parameter, values in (
                        aggregation_instance.parameters or {}
                    ).items():
                        if not isinstance(values, list):
                            continue
                        accepted = aggregation_instance.filter_parameter_domain(
                            parameter, values, input_stats
                        )
                        for value in values:
                            if value not in accepted:
                                self.pruned.append(
                                    {
                                        "operation": aggregation_instance.name,
                                        "window_length": effective_length,
                                        "parameters": {parameter: value},
                                        "reason": "outside the valid input domain",
                                    }
                                )
                    failure = aggregation_instance.check_preconditions(input_stats)
                    if failure is not None:
                        self.pruned.append(
                            {
                                "operation": aggregation_instance.name,
                                "window_length": effective_length,
                                "reason": failure,
                            }
                        )
                        continue
                    context_operator_instance = context_operator(aggregation_instance)
                    self._apply_granularity(
                        context_operator_instance, window_size, num_window
                    )
                    context_node_id = builder.create_operation_node(
                        context_operator,
                        [leaf_id],
                        context_operator_instance.get_current_parameters(),
                    )
                    window_node_ids.append(context_node_id)
                    dags.append(builder.build(context_node_id))

                dags.extend(
                    self.combine_windowed_representations(builder, window_node_ids)
                )

        return dags

    @staticmethod
    def _apply_granularity(context_operator_instance, window_size, num_window):
        parameter = getattr(context_operator_instance, "granularity_parameter", None)
        kind = getattr(context_operator_instance, "granularity_kind", None)
        if kind == "fixed":
            return
        if parameter is None or kind not in ("length", "count"):
            raise ValueError(
                f"{type(context_operator_instance).__name__} is registered as a "
                "context operator but does not declare granularity_parameter / "
                "granularity_kind, so the window-length search cannot vary it."
            )
        value = window_size if kind == "length" else num_window
        setattr(context_operator_instance, parameter, int(value))

    def combine_windowed_representations(self, builder, window_node_ids):
        dags = []
        num_chains = min(self.window_combination_chains, len(window_node_ids))
        if len(window_node_ids) < 2 or num_chains < 1:
            return dags

        for start in range(num_chains):
            ordered = window_node_ids[start:] + window_node_ids[:start]
            for combination in self._combination_operators:
                parameters = combination.get_current_parameters()
                if "preserve_leading_axis" not in parameters:
                    continue
                parameters["preserve_leading_axis"] = True

                chain_tip = ordered[0]
                for next_node_id in ordered[1:]:
                    chain_tip = builder.create_operation_node(
                        combination.__class__,
                        [chain_tip, next_node_id],
                        parameters,
                    )
                    summary_id = self._summarize_windows(builder, chain_tip)
                    dags.append(
                        builder.build(chain_tip if summary_id is None else summary_id)
                    )

                if start == 0 and self._is_vector_sequence(builder.build(chain_tip)):
                    dags.append(self._lstm_aggregation(builder, chain_tip))
        return dags

    def _summarize_windows(self, builder, node_id):
        if not (self._tasks_require_same_dims and self.expected_dimensions == 1):
            return None

        agg_operator = AggregatedRepresentation(
            target_dimensions=self.expected_dimensions, aggregate_leading=True
        )
        return builder.create_operation_node(
            agg_operator.__class__,
            [node_id],
            agg_operator.get_current_parameters(),
        )


SELECTION_STRATEGIES = ("performance", "robustness", "tradeoff", "pareto")


class UnimodalResults:
    def __init__(
        self,
        modalities,
        tasks,
        debug=False,
        store_cache=True,
        k=-1,
        metric_name="accuracy",
        selection_strategy="performance",
        tradeoff_weights=(0.5, 0.5),
        robustness_std_weight=1.0,
        robustness_one_se_parsimony=True,
        objectives=None,
    ):
        self.modality_ids = [modality.modality_id for modality in modalities]
        self.task_names = [task.model.name for task in tasks]
        self.results = {}
        self.debug = debug
        self.cache = {}
        self.store_cache = store_cache
        self.k = k
        self.metric_name = metric_name
        self.objectives = (
            [(metric_name, "max")]
            if objectives is None
            else validate_objectives(objectives)
        )
        if len(self.objectives) > 1 and selection_strategy == "performance":
            selection_strategy = "pareto"
        self.set_selection_strategy(
            selection_strategy,
            tradeoff_weights=tradeoff_weights,
            robustness_std_weight=robustness_std_weight,
            robustness_one_se_parsimony=robustness_one_se_parsimony,
        )
        for modality in self.modality_ids:
            self.results[modality] = {task_name: [] for task_name in self.task_names}
            self.cache[modality] = {task_name: [] for task_name in self.task_names}
        self.worker_stats = {}
        self.node_stats = {}
        self.reuse_stats = {}
        self.wall_clock_s = {}
        self._eval_counter = 0
        self._search_start = time.perf_counter()
        self._dag_index = None
        self._dag_index_source = None

    def add_task_result(self, task_result: ResultEntry, dags: List[RepresentationDag]):
        dag_id = task_result.dag.dag_id
        task_name = self.task_names[
            task_result.dag.nodes[-1].parameters.get("_task_idx", 0)
        ]
        if self._dag_index_source is not dags:
            self._dag_index = {dag.dag_id: dag for dag in dags}
            self._dag_index_source = dags
        task_result.dag = self._dag_index.get(dag_id, task_result.dag)
        self.results[task_result.dag.nodes[0].modality_id][task_name].append(
            task_result
        )
        # TODO: Take care of modality cache in executor
        if (
            self.store_cache
            and task_result.val_score[self.metric_name]
            > self.cache[task_result.dag.nodes[0].modality_id][task_name][-1].val_score[
                self.metric_name
            ]
        ):
            self.cache[task_result.dag.nodes[0].modality_id][task_name].append(
                task_result
            )
            self.cache[task_result.dag.nodes[0].modality_id][task_name] = self.cache[
                task_result.dag.nodes[0].modality_id
            ][task_name][: self.k]
        if self.debug:
            print(f"{task_result.dag.nodes[0].modality_id}_{task_name}: {task_result}")

    def add_result(
        self,
        scores,
        transform_time,
        task_name,
        task_time,
        dag,
        modality_id,
        modality=None,
    ):
        entry = ResultEntry(
            train_score=scores[0].average_scores,
            val_score=scores[1].average_scores,
            test_score=scores[2].average_scores,
            train_fold_scores=scores[0].fold_scores(),
            val_fold_scores=scores[1].fold_scores(),
            test_fold_scores=scores[2].fold_scores(),
            train_score_stds=scores[0].score_stds(),
            val_score_stds=scores[1].score_stds(),
            test_score_stds=scores[2].score_stds(),
            representation_time=transform_time,
            task_time=task_time,
            dag=dag,
            eval_index=self._eval_counter,
            t_since_search_start_s=time.perf_counter() - self._search_start,
            t_eval_end_unix=time.time(),
        )
        self._eval_counter += 1

        scores = [
            -item.val_score[self.metric_name]
            for item in self.results[modality_id][task_name]
        ]
        pos = (
            bisect_left(scores, -entry.val_score[self.metric_name])
            if len(scores) > 0
            else 0
        )
        self.results[modality_id][task_name].insert(pos, entry)

        if self.store_cache and pos < self.k and modality is not None:
            self.cache[modality.modality_id][task_name].insert(pos, modality)
            self.cache[modality.modality_id][task_name] = self.cache[
                modality.modality_id
            ][task_name][: self.k]

        if self.debug:
            print(f"{modality.modality_id}_{task_name}: {entry}")

    def print_results(self):
        for modality in self.modality_ids:
            for task_name in self.task_names:
                for entry in self.results[modality][task_name]:
                    print(f"{modality}_{task_name}: {entry}")

    def set_selection_strategy(
        self,
        selection_strategy,
        tradeoff_weights=None,
        robustness_std_weight=None,
        robustness_one_se_parsimony=None,
    ):
        if selection_strategy not in SELECTION_STRATEGIES:
            raise ValueError(
                f"unknown selection strategy {selection_strategy!r}, "
                f"expected one of {SELECTION_STRATEGIES}"
            )
        self.selection_strategy = selection_strategy
        if tradeoff_weights is not None:
            self.tradeoff_weights = tuple(tradeoff_weights)
        if robustness_std_weight is not None:
            self.robustness_std_weight = robustness_std_weight
        if robustness_one_se_parsimony is not None:
            self.robustness_one_se_parsimony = robustness_one_se_parsimony
        return self

    def with_selection_strategy(self, selection_strategy, **strategy_kwargs):
        view = copy.copy(self)
        return view.set_selection_strategy(selection_strategy, **strategy_kwargs)

    def _rank_entries(self, task_results, performance_metric_name):
        strategy = getattr(self, "selection_strategy", "performance")
        if strategy == "pareto":
            return rank_by_pareto(task_results, self.objectives)
        if strategy == "robustness":
            return rank_by_robustness(
                task_results,
                performance_metric_name=performance_metric_name,
                standard_deviation_weight=getattr(self, "robustness_std_weight", 1.0),
                one_se_parsimony=getattr(self, "robustness_one_se_parsimony", True),
            )
        weights = (
            getattr(self, "tradeoff_weights", (0.5, 0.5))
            if strategy == "tradeoff"
            else (1.0, 0.0)
        )
        return rank_by_tradeoff(
            task_results,
            weights=weights,
            performance_metric_name=performance_metric_name,
        )

    def get_k_best_results(
        self,
        modality,
        task,
        performance_metric_name,
        prune_cache=False,
        cache_needed=True,
    ):
        """
        Get the k best results for the given modality
        :param modality: modality to get the best results for
        :param k: number of best results
        :param task: task to get the best results for
        :param performance_metric_name: name of the performance metric to use for ranking
        """

        task_results = self.results[modality.modality_id][task.model.name]

        results, sorted_indices = self._rank_entries(
            task_results, performance_metric_name
        )

        results = results[: self.k]
        sorted_indices = sorted_indices[: self.k]
        cache = []
        if cache_needed:
            task_cache = self.cache.get(modality.modality_id, {}).get(
                task.model.name, None
            )
            if (
                isinstance(task_cache, list)
                and getattr(self, "selection_strategy", "performance") != "performance"
            ):
                task_cache = None
            if not task_cache:
                cache = []
                with decoded_lazy_leaves([modality]):
                    for result in results:
                        if dag_requires_fitting(result.dag):
                            cache.append(
                                self._fit_k_best_leaf(result.dag, modality, task)
                            )
                        else:
                            cache.append(result.dag.execute([modality]))

            elif isinstance(task_cache, list):
                cache = task_cache
            else:
                cache_items = list(task_cache.items()) if task_cache else []
                cache = [
                    cache_items[i][1] for i in sorted_indices if i < len(cache_items)
                ]

            if prune_cache:
                # Note: in case the unimodal results are loaded from a file, we need to initialize the cache for the modality and task
                if modality.modality_id not in self.operator_performance.cache:
                    self.operator_performance.cache[modality.modality_id] = {}
                if (
                    task.model.name
                    not in self.operator_performance.cache[modality.modality_id]
                ):
                    self.operator_performance.cache[modality.modality_id][
                        task.model.name
                    ] = {}
                self.operator_performance.cache[modality.modality_id][
                    task.model.name
                ] = cache

        return results, cache

    def get_pareto_front(self, modality, task, retime_repeats: int = 0):
        """Non-dominated results of ``modality`` for ``task`` under ``self.objectives``.

        With ``retime_repeats`` > 0 the front is re-timed serially first (see
        ``retime_front``), which updates the re-timed results in place.
        """
        results = self.results[modality.modality_id][task.model.name]
        if retime_repeats <= 0:
            return pareto_front(results, self.objectives)
        return retime_front(
            results,
            self.objectives,
            lambda entry: measure_inference_time(entry.dag, [modality], task),
            retime_repeats,
        )

    def _fit_k_best_leaf(self, dag, modality, task):
        supervised = any(
            _fit_requirement(node) is FitRequirement.SUPERVISED for node in dag.nodes
        )
        key = (
            repr(canonical_signature(dag, frozenset(), False)),
            str(modality.modality_id),
            tuple(task.train_indices),
            task.model.name if supervised else None,
        )
        leaves = self.__dict__.setdefault("_fitted_leaves", WeakValueDictionary())
        leaf = leaves.get(key)
        if leaf is None:
            SplitAwareDAGEvaluator.materialize(modality)
            leaf = (
                SplitAwareDAGEvaluator(dag, modality, task)
                .fit_transform(task.train_indices, range(len(modality.data)))
                .modality
            )
            leaves[key] = leaf
        else:
            leaf = copy.copy(leaf)
        leaf.fold_source = (dag, modality)
        return leaf

    @staticmethod
    def _decode_lazy_leaf_once(modality, results):
        data = modality.data if modality.has_data() else None
        if not isinstance(data, LazyFileSequence):
            return None
        if sum(not dag_requires_fitting(result.dag) for result in results) < 2:
            return None
        estimate = getattr(modality.data_loader, "estimate_decoded_bytes", None)
        metadata = (
            modality.metadata if len(modality.metadata or []) == len(data) else None
        )

    def get_k_most_robust_results(
        self,
        modality,
        task,
        performance_metric_name,
        k=None,
        standard_deviation_weight=1.0,
        one_se_parsimony=True,
    ):
        task_results = self.results[modality.modality_id][task.model.name]

        results, sorted_indices = rank_by_robustness(
            task_results,
            performance_metric_name=performance_metric_name,
            standard_deviation_weight=standard_deviation_weight,
            one_se_parsimony=one_se_parsimony,
        )

        limit = self.k if k is None else k
        return results[:limit], sorted_indices[:limit]

    def add_worker_stat(self, worker_stats, modality_id):
        self.worker_stats[modality_id] = worker_stats

    def add_reuse_stat(self, reuse_stats, modality_id):
        self.reuse_stats[modality_id] = reuse_stats

    def add_node_stat(self, node_stats, modality_id):
        self.node_stats[modality_id] = node_stats


def get_dag_by_id(dags: List[RepresentationDag], dag_id: int) -> RepresentationDag:
    for dag in dags:
        if dag.dag_id == dag_id:
            return dag
    return None
