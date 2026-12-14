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
import torch
import multiprocessing as mp
import itertools
import threading
from dataclasses import dataclass
from typing import List, Dict, Any, Generator, Optional
from systemds.scuro.drsearch.task import Task, PerformanceMeasure
from systemds.scuro.drsearch.representation_dag import (
    RepresentationDag,
    RepresentationDAGBuilder,
)
from systemds.scuro.drsearch.split_aware_evaluator import (
    SplitAwareDAGEvaluator,
    dag_requires_fitting,
)
from systemds.scuro.representations.aggregated_representation import (
    AggregatedRepresentation,
)

# Alignment graph integration (not enabled yet):
# from systemds.scuro.drsearch.alignment_graph import AlignmentGraph
# from systemds.scuro.representations.aligned_representation import (
#     AlignedRepresentation,
# )
from systemds.scuro.drsearch.algebra import (
    AlgebraConfig,
    canonical_id,
    count_explicit_prep,
    explicit_fusion_operands,
    explicit_prep_on,
    order_invariant,
    sample_stats,
)
from systemds.scuro.drsearch.objectives import pareto_front, validate_objectives
from systemds.scuro.drsearch.operator_registry import Registry
from systemds.scuro.utils.schema_helpers import get_shape

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import math
import pickle
import copy
from collections import Counter
import time
import traceback
from itertools import chain
from systemds.scuro.utils.checkpointing import CheckpointManager


def _evaluate_dag_worker(dag_pickle, task_pickle, modalities_pickle, debug=False):
    try:
        dag = pickle.loads(dag_pickle)
        task = pickle.loads(task_pickle)
        modalities_for_dag = pickle.loads(modalities_pickle)

        start_time = time.time()
        if debug:
            print(
                f"[DEBUG][worker] pid={os.getpid()} evaluating dag_root={getattr(dag, 'root_node_id', None)} task={getattr(task.model, 'name', None)}"
            )

        if dag_requires_fitting(dag, modalities_for_dag):
            evaluation = SplitAwareDAGEvaluator(
                dag, modalities_for_dag, task
            ).evaluate()
            total_time = evaluation.representation_time + evaluation.task_time
            return OptimizationResult(
                dag=dag,
                train_score=evaluation.scores[0].average_scores,
                val_score=evaluation.scores[1].average_scores,
                test_score=evaluation.scores[2].average_scores,
                runtime=total_time,
                task_name=task.model.name,
                task_time=evaluation.task_time,
                representation_time=evaluation.representation_time,
            )

        fused_representation = dag.execute(modalities_for_dag, task)
        if fused_representation is None:
            return None

        final_representation = fused_representation[
            list(fused_representation.keys())[-1]
        ]
        from systemds.scuro.utils.schema_helpers import get_shape
        from systemds.scuro.representations.aggregated_representation import (
            AggregatedRepresentation,
        )

        if task.expected_dim == 1 and get_shape(final_representation.metadata) > 1:
            agg_operator = AggregatedRepresentation()
            final_representation = agg_operator.transform(final_representation)

        eval_start = time.time()
        scores = task.run(
            final_representation.data, final_representation.transform_time
        )
        eval_time = time.time() - eval_start
        total_time = time.time() - start_time

        return OptimizationResult(
            dag=dag,
            train_score=scores[0].average_scores,
            val_score=scores[1].average_scores,
            test_score=scores[2].average_scores,
            runtime=total_time,
            task_name=task.model.name,
            task_time=eval_time,
            representation_time=total_time - eval_time,
        )
    except Exception:
        if debug:
            traceback.print_exc()
        return None


class MultimodalOptimizer:
    def __init__(
        self,
        modalities: List[Any],
        unimodal_optimization_results: Any,
        tasks: List[Any],
        k: int = 2,
        debug: bool = True,
        min_modalities: int = 2,
        max_modalities: int = None,
        metric: str = "accuracy",
        checkpoint_every: int = None,
        checkpoint_dir: Optional[str] = None,
        resume: bool = False,
        algebra: Optional[AlgebraConfig] = None,
        objectives=None,
        # Alignment graph integration (not enabled yet): an AlignmentGraph on
        # which explore_and_execute_possible_alignments() has already run, so
        # fusion DAGs can be generated once per alignment variant.
        # alignment_graph: Optional["AlignmentGraph"] = None,
    ):
        self.modalities = modalities
        # self.alignment_graph = alignment_graph
        self.objectives = (
            [(metric, "max")] if objectives is None else validate_objectives(objectives)
        )
        self.tasks = tasks
        self.k = k
        self.debug = debug
        self.min_modalities = max(2, min_modalities)
        self.max_modalities = max_modalities or len(modalities)
        self.algebra = algebra or AlgebraConfig()
        self.algebra_stats = Counter()
        self._order_invariant = order_invariant(self.algebra, tasks)

        self.operator_registry = Registry()
        self.fusion_operators = self.operator_registry.get_fusion_operators()
        self.metric_name = metric

        self.k_best_representations = self._extract_k_best_representations(
            unimodal_optimization_results
        )
        self.optimization_results = []
        self.checkpoint_every = checkpoint_every
        self.resume = resume
        self._checkpoint_manager = CheckpointManager(
            checkpoint_dir or os.getcwd(),
            "multimodal_checkpoint_",
            checkpoint_every=self.checkpoint_every,
            resume=self.resume,
        )

    def _count_results_by_task(self, results: Dict[str, List["OptimizationResult"]]):
        return {
            task_name: len(task_results) for task_name, task_results in results.items()
        }

    def resume_from_checkpoint(self):
        loaded = self._checkpoint_manager.resume_from_checkpoint(
            "eval_count_by_task", self._count_results_by_task
        )
        if loaded:
            results, _, _ = loaded
            self.optimization_results = results

    def get_pareto_front(self, task_name: str) -> List["OptimizationResult"]:
        """Non-dominated results for ``task_name`` under ``self.objectives``."""
        return pareto_front(self.optimization_results[task_name], self.objectives)

    def _ensure_results_initialized(self) -> Dict[str, List["OptimizationResult"]]:
        if not isinstance(self.optimization_results, dict):
            self.optimization_results = {}
        for task in self.tasks:
            self.optimization_results.setdefault(task.model.name, [])
        return self.optimization_results

    def optimize_parallel(
        self, max_combinations: int = None, max_workers: int = 2, batch_size: int = 4
    ) -> Dict[str, List["OptimizationResult"]]:
        self.resume_from_checkpoint()
        all_results = self._ensure_results_initialized()

        for task in self.tasks:
            task_copy = copy.deepcopy(task)
            if self.debug:
                print(
                    f"[DEBUG] Optimizing multimodal fusion for task: {task.model.name}"
                )
            evaluated_count = self._checkpoint_manager.counts_by_key.get(
                task.model.name, 0
            )
            skip_remaining = self._checkpoint_manager.skip_remaining_by_key.get(
                task.model.name, 0
            )
            outstanding = set()
            stop_generation = False

            modalities_for_task = list(
                chain.from_iterable(
                    self.k_best_representations[task.model.name].values()
                )
            )
            task_pickle = pickle.dumps(task_copy)
            modalities_pickle = pickle.dumps(modalities_for_task)
            ctx = mp.get_context("spawn")
            start = time.time()
            with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
                for modality_subset in self._generate_modality_combinations():
                    if stop_generation:
                        break
                    if self.debug:
                        print(f"[DEBUG] Evaluating modality subset: {modality_subset}")

                    for repr_combo in self._generate_representation_combinations(
                        modality_subset, task.model.name
                    ):
                        if stop_generation:
                            break

                        for dag in self._generate_fusion_dags(
                            modality_subset, repr_combo, task.model.name
                        ):
                            if max_combinations and evaluated_count >= max_combinations:
                                stop_generation = True
                                break
                            if skip_remaining > 0:
                                skip_remaining -= 1
                                evaluated_count += 1
                                continue

                            dag_pickle = pickle.dumps(dag)
                            fut = ex.submit(
                                _evaluate_dag_worker,
                                dag_pickle,
                                task_pickle,
                                modalities_pickle,
                                self.debug,
                            )
                            outstanding.add(fut)

                            if len(outstanding) >= batch_size:
                                done, not_done = wait(
                                    outstanding, return_when=FIRST_COMPLETED
                                )
                                for fut_done in done:
                                    try:
                                        result = fut_done.result()
                                        if result is not None:
                                            all_results[task.model.name].append(result)
                                    except Exception:
                                        if self.debug:
                                            traceback.print_exc()
                                        self._checkpoint_manager.save_checkpoint(
                                            self.optimization_results,
                                            "eval_count_by_task",
                                            {},
                                        )
                                    evaluated_count += 1
                                    self._checkpoint_manager.increment(
                                        task.model.name, 1
                                    )
                                    self._checkpoint_manager.checkpoint_if_due(
                                        self.optimization_results, "eval_count_by_task"
                                    )
                                    if self.debug and evaluated_count % 100 == 0:
                                        print(
                                            f"[DEBUG] Evaluated {evaluated_count} combinations..."
                                        )
                                    else:
                                        print(".", end="")
                                outstanding = set(not_done)

                    break

                if outstanding:
                    done, not_done = wait(outstanding)
                    for fut_done in done:
                        try:
                            result = fut_done.result()
                            if result is not None:
                                all_results[task.model.name].append(result)
                        except Exception:
                            if self.debug:
                                traceback.print_exc()
                            self._checkpoint_manager.save_checkpoint(
                                self.optimization_results, "eval_count_by_task", {}
                            )
                        evaluated_count += 1
                        self._checkpoint_manager.increment(task.model.name, 1)
                        self._checkpoint_manager.checkpoint_if_due(
                            self.optimization_results, "eval_count_by_task"
                        )
                        if self.debug and evaluated_count % 100 == 0:
                            print(
                                f"[DEBUG] Evaluated {evaluated_count} combinations..."
                            )
                        else:
                            print(".", end="")
            end = time.time()
            if self.debug:
                print(f"\n[DEBUG] Total optimization time: {end-start}")
                print(
                    f"[DEBUG] Task completed: {len(all_results[task.model.name])} valid combinations evaluated"
                )

        if self.debug:
            print(f"[DEBUG] Optimization completed")

        return all_results

    def _extract_k_best_representations(
        self, unimodal_optimization_results: Any
    ) -> Dict[str, Dict[str, List[Any]]]:
        k_best = {}

        for task in self.tasks:
            k_best[task.model.name] = {}

            for modality in self.modalities:
                k_best_results, cached_data = (
                    unimodal_optimization_results.get_k_best_results(
                        modality, task, self.metric_name
                    )
                )

                k_best[task.model.name][modality.modality_id] = cached_data

        return k_best

    def _generate_modality_combinations(self) -> Generator[List[str], None, None]:
        modality_ids = [mod.modality_id for mod in self.modalities]

        for r in range(
            self.min_modalities, min(self.max_modalities + 1, len(modality_ids) + 1)
        ):
            for modality_subset in itertools.combinations(modality_ids, r):
                yield list(modality_subset)

    def _generate_representation_combinations(
        self, modality_subset: List[str], task_name: str
    ) -> Generator[Dict[str, int], None, None]:
        representation_options = []

        for modality_id in modality_subset:
            num_representations = len(
                self.k_best_representations[task_name][modality_id]
            )
            representation_options.append(list(range(num_representations)))

        for combo in itertools.product(*representation_options):
            yield {
                modality_id: repr_idx
                for modality_id, repr_idx in zip(modality_subset, combo)
            }

    def _generate_fusion_dags(
        self,
        modality_subset: List[str],
        representation_combo: Dict[str, int],
        task_name: str = None,
    ) -> Generator[RepresentationDag, None, None]:
        leaf_infos = [(m, representation_combo[m]) for m in modality_subset]
        leaf_stats = (
            {
                (m, i): sample_stats(self.k_best_representations[task_name][m][i])
                for m, i in leaf_infos
            }
            if explicit_prep_on(self.algebra) and task_name is not None
            else None
        )

        def gen_trees(indices: List[int]):
            if len(indices) == 1:
                yield indices[0]
                return
            for split in range(1, len(indices)):
                for left_idxs in itertools.combinations(indices, split):
                    left = list(left_idxs)
                    right = [i for i in indices if i not in left]
                    for l_tree in gen_trees(left):
                        for r_tree in gen_trees(right):
                            yield (l_tree, r_tree)

        def build_variants(
            subtree, base_builder: RepresentationDAGBuilder, leaf_id_map
        ):
            variants = []

            if isinstance(subtree, int):
                variants.append((base_builder, leaf_id_map[subtree]))
                return variants

            left_sub, right_sub = subtree

            left_variants = build_variants(
                left_sub, copy.deepcopy(base_builder), leaf_id_map
            )

            for left_builder, left_root in left_variants:
                right_variants = build_variants(
                    right_sub, copy.deepcopy(left_builder), leaf_id_map
                )

                for right_builder, right_root in right_variants:
                    for fusion_op_class in self.fusion_operators:
                        new_builder = copy.deepcopy(right_builder)
                        fusion_op = fusion_op_class()
                        params = fusion_op.get_current_parameters()
                        inputs = [left_root, right_root]
                        if leaf_stats is not None:
                            inputs = explicit_fusion_operands(
                                new_builder,
                                fusion_op.__class__,
                                params,
                                inputs,
                                leaf_stats,
                                self.algebra,
                            )
                        fusion_id = new_builder.create_operation_node(
                            fusion_op.__class__, inputs, params
                        )
                        variants.append((new_builder, fusion_id))

            return variants

        n = len(leaf_infos)
        dedup_permutations = self.algebra.exhaustive_dedup_permutations
        # gen_trees already yields every leaf order, so permuting the leaves repeats each tree n! times.
        leaf_orders = (
            [leaf_infos]
            if dedup_permutations
            else itertools.permutations(leaf_infos, n)
        )
        seen_canonical = set()

        # Alignment graph integration (not enabled yet): every fusion DAG would
        # be generated once per alignment variant. The first variant is the
        # empty one, which keeps the current, unaligned DAGs.
        #
        # alignment_variants = (
        #     self.alignment_graph.find_representation_subset_alignments(
        #         [modality_id for modality_id, _ in leaf_infos]
        #     )
        #     if self.alignment_graph is not None
        #     else [[]]
        # )
        # for alignment_variant in alignment_variants:
        #     plan_per_modality = {
        #         plan.source_representation_id: plan for plan in alignment_variant
        #     }
        #     ... the loop below, indented by one level ...

        for permuted_leaf_infos in leaf_orders:
            base_builder = RepresentationDAGBuilder()
            leaf_id_map = {}
            for idx, (modality_id, repr_idx) in enumerate(permuted_leaf_infos):
                nodeid = base_builder.create_leaf_node(modality_id, repr_idx)
                # Alignment graph integration (not enabled yet): a leaf that
                # has to be aligned gets an AlignedRepresentation node on top.
                # The plan's string goes into the parameters because the DAG's
                # pipeline id only sees plain values.
                #
                # plan = plan_per_modality.get(modality_id)
                # if plan is not None:
                #     nodeid = base_builder.create_operation_node(
                #         AlignedRepresentation,
                #         [nodeid],
                #         {"matching_sequence": plan, "description": str(plan)},
                #     )
                leaf_id_map[idx] = nodeid

            indices = list(range(n))

            for tree in gen_trees(indices):
                variants = build_variants(tree, base_builder, leaf_id_map)
                for builder_variant, root_id in variants:
                    self.algebra_stats["exhaustive_generated"] += (
                        math.factorial(n) if dedup_permutations else 1
                    )
                    if dedup_permutations:
                        self.algebra_stats["exhaustive_after_permutation_dedup"] += 1
                    try:
                        dag = builder_variant.build(root_id)
                    except ValueError:
                        if self.debug:
                            print(f"[DEBUG] Skipping invalid DAG for root {root_id}")
                        continue
                    if self.algebra.exhaustive_canonical:
                        cid = canonical_id(
                            dag, self.algebra.laws, self._order_invariant
                        )
                        if cid in seen_canonical:
                            continue
                        seen_canonical.add(cid)
                        self.algebra_stats["exhaustive_after_canonical"] += 1
                    if leaf_stats is not None:
                        count_explicit_prep(self.algebra_stats, dag)
                    yield dag

    def _evaluate_dag(self, dag: RepresentationDag, task: Task) -> "OptimizationResult":
        start_time = time.time()
        try:

            modalities_for_dag = list(
                chain.from_iterable(
                    self.k_best_representations[task.model.name].values()
                )
            )
            if dag_requires_fitting(dag, modalities_for_dag):
                evaluation = SplitAwareDAGEvaluator(
                    dag, modalities_for_dag, task
                ).evaluate()
                total_time = evaluation.representation_time + evaluation.task_time
                return OptimizationResult(
                    dag=dag,
                    train_score=evaluation.scores[0].average_scores,
                    val_score=evaluation.scores[1].average_scores,
                    test_score=evaluation.scores[2].average_scores,
                    runtime=total_time,
                    representation_time=evaluation.representation_time,
                    task_name=task.model.name,
                    task_time=evaluation.task_time,
                )

            fused_representation = dag.execute(
                list(
                    chain.from_iterable(
                        self.k_best_representations[task.model.name].values()
                    )
                ),
                task,
                enable_cache=False,
            )

            torch.cuda.empty_cache()

            if fused_representation is None:
                return None

            if task.expected_dim == 1 and get_shape(fused_representation.metadata) > 1:
                agg_operator = AggregatedRepresentation()
                fused_representation = agg_operator.transform(fused_representation)

            eval_start = time.time()
            scores = task.run(
                fused_representation.data, fused_representation.transform_time
            )
            eval_time = time.time() - eval_start

            total_time = time.time() - start_time
            del fused_representation
            return OptimizationResult(
                dag=dag,
                train_score=scores[0].average_scores,
                val_score=scores[1].average_scores,
                test_score=scores[2].average_scores,
                runtime=total_time,
                representation_time=total_time - eval_time,
                task_name=task.model.name,
                task_time=eval_time,
            )

        except Exception as e:
            print(f"Error evaluating DAG: {e}")
            traceback.print_exc()
            return None

    def _get_modality_by_id_and_instance_id(self, modalities, modality_id, instance_id):
        counter = 0
        for modality in modalities:
            if modality.modality_id == modality_id:
                if counter == instance_id or instance_id == -1:
                    return modality
                else:
                    counter += 1
        return None

    def optimize(
        self, max_combinations: int = None
    ) -> Dict[str, List["OptimizationResult"]]:
        self.resume_from_checkpoint()
        all_results = self._ensure_results_initialized()

        for task in self.tasks:
            if self.debug:
                print(
                    f"[DEBUG] Optimizing multimodal fusion for task: {task.model.name}"
                )
            evaluated_count = self._checkpoint_manager.counts_by_key.get(
                task.model.name, 0
            )
            skip_remaining = self._checkpoint_manager.skip_remaining_by_key.get(
                task.model.name, 0
            )

            for modality_subset in self._generate_modality_combinations():
                if self.debug:
                    print(f"[DEBUG] Evaluating modality subset: {modality_subset}")

                for repr_combo in self._generate_representation_combinations(
                    modality_subset, task.model.name
                ):

                    for dag in self._generate_fusion_dags(
                        modality_subset, repr_combo, task.model.name
                    ):
                        if max_combinations and evaluated_count >= max_combinations:
                            break
                        if skip_remaining > 0:
                            skip_remaining -= 1
                            evaluated_count += 1
                            continue

                        result = self._evaluate_dag(dag, task)
                        if result is not None:
                            all_results[task.model.name].append(result)

                        evaluated_count += 1
                        self._checkpoint_manager.increment(task.model.name, 1)
                        self._checkpoint_manager.checkpoint_if_due(
                            self.optimization_results, "eval_count_by_task"
                        )

                        if self.debug and evaluated_count % 100 == 0:
                            print(f"    Evaluated {evaluated_count} combinations...")

                    if max_combinations and evaluated_count >= max_combinations:
                        break

                if max_combinations and evaluated_count >= max_combinations:
                    break

            if self.debug:
                print(
                    f"[DEBUG] Task completed: {len(all_results[task.model.name])} valid combinations evaluated"
                )

        if self.debug:
            print(f"[DEBUG] Optimization completed")

        return all_results

    def store_results(self, file_name=None):
        if file_name is None:
            import time

            timestr = time.strftime("%Y%m%d-%H%M%S")
            file_name = "multimodal_optimizer" + timestr + ".pkl"

        with open(file_name, "wb") as f:
            pickle.dump(self.optimization_results, f)


@dataclass
class OptimizationResult:
    dag: RepresentationDag
    train_score: PerformanceMeasure = None
    val_score: PerformanceMeasure = None
    test_score: PerformanceMeasure = None
    runtime: float = 0.0
    task_time: float = 0.0
    representation_time: float = 0.0
    task_name: str = ""
    tradeoff_score: float = 0.0
