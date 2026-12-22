/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

package org.apache.sysds.runtime.instructions.ooc;

import org.apache.commons.lang3.NotImplementedException;
import org.apache.commons.logging.Log;
import org.apache.commons.logging.LogFactory;
import org.apache.sysds.api.DMLScript;
import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.controlprogram.context.ExecutionContext;
import org.apache.sysds.runtime.instructions.Instruction;
import org.apache.sysds.runtime.instructions.OOCInstructionParser;
import org.apache.sysds.runtime.instructions.cp.CPInstruction;
import org.apache.sysds.runtime.instructions.spark.data.IndexedMatrixValue;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.runtime.matrix.data.MatrixIndexes;
import org.apache.sysds.runtime.matrix.operators.Operator;
import org.apache.sysds.runtime.ooc.stats.OOCEventLog;
import org.apache.sysds.runtime.ooc.stream.FilteredOOCStream;
import org.apache.sysds.runtime.ooc.stream.MergedOOCStream;
import org.apache.sysds.runtime.ooc.stream.SplittingOOCStream;
import org.apache.sysds.runtime.ooc.stream.StreamContext;
import org.apache.sysds.runtime.ooc.stream.TaskContext;
import org.apache.sysds.runtime.ooc.util.OOCInstructionUtils;
import scala.Tuple2;

import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.TreeMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.ForkJoinTask;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.BiConsumer;
import java.util.function.BiFunction;
import java.util.function.Consumer;
import java.util.function.Function;

public abstract class OOCInstruction extends Instruction {
	public static final boolean ALLOW_PIPELINING = OOCInstructionUtils.ALLOW_PIPELINING;
	public static final ExecutorService COMPUTE_EXECUTOR = OOCInstructionUtils.COMPUTE_EXECUTOR;
	protected static final Log LOG = LogFactory.getLog(OOCInstruction.class.getName());
	private long nanoTime;

	public enum OOCType {
		Reblock, Tee, Binary, Ternary, Unary, AggregateUnary, AggregateBinary, AggregateTernary, MAPMM, MMTSJ,
		MAPMMCHAIN, Reorg, CM, COV, Ctable, MatrixIndexing, ParameterizedBuiltin, Rand, Append, Quaternary, Reshape
	}

	protected final OOCInstruction.OOCType _ooctype;
	protected final boolean _requiresLabelUpdate;
	protected StreamContext _streamContext;
	public final int _callerId;

	protected OOCInstruction(OOCInstruction.OOCType type, String opcode, String istr) {
		this(type, null, opcode, istr);
	}

	protected OOCInstruction(OOCInstruction.OOCType type, Operator op, String opcode, String istr) {
		super(op);
		_ooctype = type;
		instString = istr;
		instOpcode = opcode;

		_requiresLabelUpdate = super.requiresLabelUpdate();

		_callerId = DMLScript.OOC_LOG_EVENTS ? OOCEventLog.registerCaller(getExtendedOpcode() + "_" + hashCode()) : 0;
	}

	public static int getComputeInFlight() {
		return OOCInstructionUtils.getComputeInFlight();
	}

	public static int getComputeBackpressureThreshold() {
		return OOCInstructionUtils.getComputeBackpressureThreshold();
	}

	@Override
	public IType getType() {
		return IType.OUT_OF_CORE;
	}

	public OOCInstruction.OOCType getOOCInstructionType() {
		return _ooctype;
	}

	@Override
	public boolean requiresLabelUpdate() {
		return _requiresLabelUpdate;
	}

	@Override
	public String getGraphString() {
		return getOpcode();
	}

	@Override
	public Instruction preprocessInstruction(ExecutionContext ec) {
		Instruction tmp = super.preprocessInstruction(ec);

		// Keep consistent with CP/SP instruction patching semantics.
		if(tmp.requiresLabelUpdate()) {
			String updInst = CPInstruction.updateLabels(tmp.toString(), ec.getVariables());
			tmp = OOCInstructionParser.parseSingleInstruction(updInst);
		}

		// Record event start timestamp on the instruction instance that will execute.
		if (DMLScript.OOC_LOG_EVENTS && tmp instanceof OOCInstruction)
			((OOCInstruction) tmp).nanoTime = System.nanoTime();

		return tmp;
	}

	@Override
	public abstract void processInstruction(ExecutionContext ec);

	@Override
	public void postprocessInstruction(ExecutionContext ec) {
		_streamContext = null;
		if(DMLScript.LINEAGE_DEBUGGER)
			ec.maintainLineageDebuggerInfo(this);
		if (DMLScript.OOC_LOG_EVENTS)
			OOCEventLog.onComputeEvent(_callerId, nanoTime, System.nanoTime());
	}

	protected StreamContext getContext() {
		if(_streamContext == null)
			_streamContext = new StreamContext(_callerId, getExtendedOpcode());
		return _streamContext;
	}

	protected void addInStream(OOCStream<?>... queue) {
		if(_streamContext == null)
			_streamContext = new StreamContext(_callerId, getExtendedOpcode());
		_streamContext.addInStream(queue);
	}

	protected void addOutStream(OOCStream<?>... queue) {
		if(_streamContext == null)
			_streamContext = new StreamContext(_callerId, getExtendedOpcode());
		_streamContext.addOutStream(queue);
	}

	protected boolean inStreamsDefined() {
		return _streamContext != null && _streamContext.inStreamsDefined();
	}

	protected boolean outStreamsDefined() {
		return _streamContext != null && _streamContext.outStreamsDefined();
	}

	protected <T> OOCStream<T> createWritableStream() {
		return new SubscribableTaskQueue<>();
	}

	protected <T> CompletableFuture<Void> filterOOC(OOCStream<T> qIn, Consumer<T> processor, Function<T, Boolean> predicate) {
		return filterOOC(qIn, processor, predicate, null);
	}

	protected <T> CompletableFuture<Void> filterOOC(OOCStream<T> qIn, Consumer<T> processor, Function<T, Boolean> predicate, Consumer<T> onNotProcessed) {
		if (!inStreamsDefined() || !outStreamsDefined())
			throw new NotImplementedException("filterOOC requires manual specification of all input and output streams for error propagation");

		CompletableFuture<Void> future = submitOOCTasks(qIn, c -> processor.accept(c.get()),
			p -> predicate.apply(p.get()),
			onNotProcessed != null ? (i, tmp) -> onNotProcessed.accept(tmp.get()) : null);
		qIn.start();
		return future;
	}

	protected <T> OOCStream<T> filteredOOCStream(OOCStream<T> qIn, Function<T, Boolean> predicate) {
		return new FilteredOOCStream<>(qIn, predicate);
	}

	protected <T> OOCStream<T> mergeOOCStreams(List<OOCStream<T>> streams) {
		return new MergedOOCStream<>(streams);
	}

	@SuppressWarnings({"unchecked"})
	protected <T> OOCStream<T> mergeOOCStreams(OOCStream<T>... streams) {
		return new MergedOOCStream<>(streams);
	}

	protected <T> List<OOCStream<T>> splitOOCStream(OOCStream<T> source, Function<T, Integer> partitionFunc,
		int numPartitions) {
		SplittingOOCStream<T> split = new SplittingOOCStream<>(source, partitionFunc, numPartitions);
		List<OOCStream<T>> out = new ArrayList<>(numPartitions);
		for(int i = 0; i < numPartitions; i++)
			out.add(split.getSubStream(i));
		return out;
	}

	protected <T, R> CompletableFuture<Void> mapOOC(OOCStream<T> qIn, OOCStream<R> qOut, Function<T, R> mapper) {
		return mapOptionalOOC(qIn, qOut, tmp -> Optional.of(mapper.apply(tmp)));
	}

	protected <T, R> CompletableFuture<Void> expandOOC(OOCStream<T> qIn, OOCStream<R> qOut, Function<T, Collection<R>> op) {
		addInStream(qIn);
		addOutStream(qOut);

		AtomicInteger deferredCtr = new AtomicInteger(1);
		CompletableFuture<Void> future = new CompletableFuture<>();

		submitOOCTasks(qIn, tmp -> {
			Collection<R> out = op.apply(tmp.get());
			if(!out.isEmpty()) {
				deferredCtr.getAndIncrement();
				TaskContext.defer(() -> {
					out.forEach(qOut::enqueue);
					if(deferredCtr.decrementAndGet() == 0)
						future.complete(null);
				});
			}
		}).thenRun(() -> {
			if(deferredCtr.decrementAndGet() == 0)
				future.complete(null);
		}).exceptionally(err -> {
			future.completeExceptionally(err);
			return null;
		});
		qIn.start();

		return future.thenRun(qOut::closeInput).exceptionally(err -> {
			DMLRuntimeException dmlErr = DMLRuntimeException.of(err);
			qOut.propagateFailure(dmlErr);
			throw dmlErr;
		});
	}

	protected <T, R> CompletableFuture<Void> mapOptionalOOC(OOCStream<T> qIn, OOCStream<R> qOut, Function<T, Optional<R>> optionalMapper) {
		addInStream(qIn);
		addOutStream(qOut);

		AtomicInteger deferredCtr = new AtomicInteger(1);
		CompletableFuture<Void> future = new CompletableFuture<>();

		Consumer<OOCStream.QueueCallback<T>> exec = tmp -> {
			Optional<R> r;
			try {
				r = optionalMapper.apply(tmp.get());
			}
			catch(Exception e) {
				throw e instanceof DMLRuntimeException ? (DMLRuntimeException) e : new DMLRuntimeException(e);
			}
			r.ifPresent(t -> {
				deferredCtr.incrementAndGet();
				// Defer to clean the stack of large objects
				TaskContext.defer(() -> {
					qOut.enqueue(t);
					if(deferredCtr.decrementAndGet() == 0)
						future.complete(null);
				});
			});
		};

		submitOOCTasks(qIn, exec, tmp -> {
					// Try to run as a predicate to prefer pipelining rather than fan-out
					if(ALLOW_PIPELINING && ForkJoinTask.getPool() == COMPUTE_EXECUTOR && TaskContext.canPipe()) {
						exec.accept(tmp);
						return false;
					}
					return true;
				}, null)
			.thenRun(() -> {
				if(deferredCtr.decrementAndGet() == 0)
					future.complete(null);
			})
			.exceptionally(err -> {
				future.completeExceptionally(err);
				return null;
			});
		qIn.start();

		return future.thenRun(qOut::closeInput).exceptionally(err -> {
			DMLRuntimeException dmlErr = DMLRuntimeException.of(err);
			qOut.propagateFailure(dmlErr);
			throw dmlErr;
		});
	}

	protected <R, P> CompletableFuture<Void> broadcastJoinOOC(OOCStream<IndexedMatrixValue> qIn, OOCStream<IndexedMatrixValue> broadcast, OOCStream<R> qOut, BiFunction<IndexedMatrixValue, BroadcastedElement, R> mapper, Function<IndexedMatrixValue, P> on) {
		return broadcastJoinOOC(qIn, broadcast, qOut, mapper, on, on);
	}

	protected <R, P> CompletableFuture<Void> broadcastJoinOOC(OOCStream<IndexedMatrixValue> qIn, OOCStream<IndexedMatrixValue> broadcast, OOCStream<R> qOut, BiFunction<IndexedMatrixValue, BroadcastedElement, R> mapper, Function<IndexedMatrixValue, P> onLeft, Function<IndexedMatrixValue, P> onRight) {
		addInStream(qIn, broadcast);
		addOutStream(qOut);

		Map<P, List<OOCStream.QueueCallback<IndexedMatrixValue>>> waitingLeft = new ConcurrentHashMap<>();
		Map<P, OOCStream.QueueCallback<IndexedMatrixValue>> broadcastByKey = new ConcurrentHashMap<>();
		Map<P, BroadcastedElement> broadcastElemByKey = new ConcurrentHashMap<>();
		Object lock = new Object();

		CompletableFuture<Void> fut = submitOOCTasks(List.of(qIn, broadcast), (i, tmp) -> {
			P key = i == 0 ? onLeft.apply(tmp.get()) : onRight.apply(tmp.get());
			if(i == 0) {
				OOCStream.QueueCallback<IndexedMatrixValue> bCb;
				BroadcastedElement b;
				synchronized(lock) {
					bCb = broadcastByKey.get(key);
					b = broadcastElemByKey.get(key);
					if(bCb == null) {
						waitingLeft.computeIfAbsent(key, k -> new ArrayList<>()).add(tmp.keepOpen());
						return;
					}
					bCb = bCb.keepOpen();
				}
				try(OOCStream.QueueCallback<IndexedMatrixValue> pinned = bCb) {
					b.value = pinned.get();
					qOut.enqueue(mapper.apply(tmp.get(), b));
					if(b.tryRelease()) {
						OOCStream.QueueCallback<IndexedMatrixValue> removed;
						synchronized(lock) {
							removed = broadcastByKey.remove(key);
							broadcastElemByKey.remove(key);
						}
						if(removed != null)
							removed.close();
					}
				}
			}
			else {
				OOCStream.QueueCallback<IndexedMatrixValue> kept = tmp.keepOpen();
				BroadcastedElement b = new BroadcastedElement(tmp.get().getIndexes());
				b.value = kept.get();
				List<OOCStream.QueueCallback<IndexedMatrixValue>> queued;
				synchronized(lock) {
					broadcastByKey.put(key, kept);
					broadcastElemByKey.put(key, b);
					queued = waitingLeft.remove(key);
				}
				if(queued != null) {
					for(OOCStream.QueueCallback<IndexedMatrixValue> leftCb : queued) {
						try(leftCb) {
							qOut.enqueue(mapper.apply(leftCb.get(), b));
							if(b.tryRelease()) {
								OOCStream.QueueCallback<IndexedMatrixValue> removed;
								synchronized(lock) {
									removed = broadcastByKey.remove(key);
									broadcastElemByKey.remove(key);
								}
								if(removed != null)
									removed.close();
							}
						}
					}
				}
			}
		});

		final StreamContext context = _streamContext.copy();
		qIn.start();
		broadcast.start();
		return fut.thenRun(() -> {
			broadcastByKey.values().forEach(OOCStream.QueueCallback::close);
			broadcastByKey.clear();
			broadcastElemByKey.clear();
			waitingLeft.values().forEach(l -> l.forEach(OOCStream.QueueCallback::close));
			waitingLeft.clear();
			qOut.closeInput();
		}).exceptionally(t -> {
			broadcastByKey.values().forEach(OOCStream.QueueCallback::close);
			broadcastByKey.clear();
			waitingLeft.values().forEach(l -> l.forEach(OOCStream.QueueCallback::close));
			waitingLeft.clear();
			context.failAll(DMLRuntimeException.of(t));
			return null;
		});
	}

	protected <R, P> CompletableFuture<Void> joinManyOOC(OOCStream<IndexedMatrixValue> left,
		OOCStream<IndexedMatrixValue> right, OOCStream<R> out,
		BiFunction<IndexedMatrixValue, IndexedMatrixValue, R> mapper, Function<IndexedMatrixValue, P> leftOn,
		Function<IndexedMatrixValue, P> rightOn, int releaseLeftCount, int releaseRightCount) {
		addInStream(left, right);
		addOutStream(out);

		Map<P, Tuple2<List<OOCStream.QueueCallback<IndexedMatrixValue>>, List<OOCStream.QueueCallback<IndexedMatrixValue>>>> joinMap =
			new ConcurrentHashMap<>();

		CompletableFuture<Void> fut = submitOOCTasks(List.of(left, right), (i, tmp) -> {
			boolean leftItem = i == 0;
			P key = (leftItem ? leftOn : rightOn).apply(tmp.get());
			Tuple2<List<OOCStream.QueueCallback<IndexedMatrixValue>>, List<OOCStream.QueueCallback<IndexedMatrixValue>>> tuple =
				joinMap.computeIfAbsent(key, k -> new Tuple2<>(new ArrayList<>(releaseRightCount), new ArrayList<>(releaseLeftCount)));
			OOCStream.QueueCallback<IndexedMatrixValue> kept = tmp.keepOpen();
			List<OOCStream.QueueCallback<IndexedMatrixValue>> matchesCopy;
			boolean remove;
			synchronized(tuple) {
				List<OOCStream.QueueCallback<IndexedMatrixValue>> toInsert = leftItem ? tuple._1 : tuple._2;
				List<OOCStream.QueueCallback<IndexedMatrixValue>> matches = leftItem ? tuple._2 : tuple._1;
				toInsert.add(kept);
				matchesCopy = new ArrayList<>(matches.size());
				for(OOCStream.QueueCallback<IndexedMatrixValue> m : matches)
					matchesCopy.add(m.keepOpen());
				remove = tuple._1.size() == releaseRightCount && tuple._2.size() == releaseLeftCount;
			}

			for(OOCStream.QueueCallback<IndexedMatrixValue> m : matchesCopy) {
				try(m) {
					R res = leftItem ? mapper.apply(tmp.get(), m.get()) : mapper.apply(m.get(), tmp.get());
					out.enqueue(res);
				}
			}

			if(remove && joinMap.remove(key, tuple)) {
				synchronized(tuple) {
					tuple._1.forEach(OOCStream.QueueCallback::close);
					tuple._2.forEach(OOCStream.QueueCallback::close);
					tuple._1.clear();
					tuple._2.clear();
				}
			}
		});

		left.start();
		right.start();
		return fut.thenRun(() -> {
			joinMap.values().forEach(tuple -> {
				synchronized(tuple) {
					tuple._1.forEach(OOCStream.QueueCallback::close);
					tuple._2.forEach(OOCStream.QueueCallback::close);
					tuple._1.clear();
					tuple._2.clear();
				}
			});
			joinMap.clear();
			out.closeInput();
		}).exceptionally(t -> {
			joinMap.values().forEach(tuple -> {
				synchronized(tuple) {
					tuple._1.forEach(OOCStream.QueueCallback::close);
					tuple._2.forEach(OOCStream.QueueCallback::close);
					tuple._1.clear();
					tuple._2.clear();
				}
			});
			joinMap.clear();
			out.propagateFailure(DMLRuntimeException.of(t));
			return null;
		});
	}

	protected static class BroadcastedElement {
		private final MatrixIndexes idx;
		private IndexedMatrixValue value;
		private boolean release;
		private int processCtr;

		public BroadcastedElement(MatrixIndexes idx) {
			this.idx = idx;
			this.release = false;
		}

		public synchronized void release() {
			release = true;
		}

		public synchronized boolean canRelease() {
			return release;
		}

		public synchronized boolean tryRelease() {
			if(release) {
				release = false; // To not double release
				return true;
			}
			return false;
		}

		public synchronized int incrProcessCtrAndGet() {
			processCtr++;
			return processCtr;
		}

		public MatrixIndexes getIndex() {
			return idx;
		}

		public IndexedMatrixValue getValue() {
			return value;
		}
	}

	protected <R> CompletableFuture<Void> joinOOC(OOCStream<IndexedMatrixValue> qIn1, OOCStream<IndexedMatrixValue> qIn2, OOCStream<R> qOut, BiFunction<IndexedMatrixValue, IndexedMatrixValue, R> mapper, Function<IndexedMatrixValue, MatrixIndexes> on) {
		return joinOOC(List.of(qIn1, qIn2), qOut, t -> mapper.apply(t.get(0), t.get(1)), on);
	}

	protected <R> CompletableFuture<Void> joinOOC(List<OOCStream<IndexedMatrixValue>> qIn, OOCStream<R> qOut, Function<List<IndexedMatrixValue>, R> mapper, Function<IndexedMatrixValue, MatrixIndexes> on) {
		int inSize = qIn.size();
		return joinOOC(qIn, qOut, mapper, Collections.nCopies(inSize, on), t -> Collections.nCopies(inSize, t));
	}

	protected <R, P> CompletableFuture<Void> joinOOC(List<OOCStream<IndexedMatrixValue>> qIn, OOCStream<R> qOut, Function<List<IndexedMatrixValue>, R> mapper, List<Function<IndexedMatrixValue, P>> on, Function<P, List<MatrixIndexes>> invOn) {
		if(qIn == null || on == null || qIn.size() != on.size())
			throw new DMLRuntimeException("joinOOC(list) requires the same number of streams and key functions.");

		final int n = qIn.size();
		@SuppressWarnings("unchecked")
		Map<P, OOCStream.QueueCallback<IndexedMatrixValue>[]> seen = new ConcurrentHashMap<>();

		addInStream(qIn.toArray(OOCStream[]::new));
		addOutStream(qOut);

		CompletableFuture<Void> future = submitOOCTasks(qIn, (i, tmp) -> {
			P key = on.get(i).apply(tmp.get());
			@SuppressWarnings("unchecked")
			OOCStream.QueueCallback<IndexedMatrixValue>[] arr = seen.computeIfAbsent(key,
				k -> new OOCStream.QueueCallback[n]);
			boolean ready;
			synchronized(arr) {
				arr[i] = tmp.keepOpen();
				ready = true;
				for(int j = 0; j < arr.length; j++) {
					if(arr[j] == null) {
						ready = false;
						break;
					}
				}
			}

			if(!ready || !seen.remove(key, arr))
				return;

			try {
				List<IndexedMatrixValue> imvs = new ArrayList<>(n);
				for(int j = 0; j < n; j++)
					imvs.add(arr[j].get());
				qOut.enqueue(mapper.apply(imvs));
			}
			finally {
				for(int j = 0; j < n; j++)
					arr[j].close();
			}
		});

		qIn.forEach(OOCStream::start);
		return future.thenRun(() -> {
			seen.values().forEach(arr -> {
				for(OOCStream.QueueCallback<IndexedMatrixValue> cb : arr)
					if(cb != null)
						cb.close();
			});
			seen.clear();
			qOut.closeInput();
		}).exceptionally(err -> {
			seen.values().forEach(arr -> {
				for(OOCStream.QueueCallback<IndexedMatrixValue> cb : arr)
					if(cb != null)
						cb.close();
			});
			seen.clear();
			qOut.propagateFailure(DMLRuntimeException.of(err));
			return null;
		});
	}

	protected CompletableFuture<Void> groupedReduceOOC(OOCStream<IndexedMatrixValue> qIn, OOCStream<IndexedMatrixValue> qOut, BiFunction<IndexedMatrixValue, IndexedMatrixValue, IndexedMatrixValue> reduce, int emitCount) {
		addInStream(qIn);
		addOutStream(qOut);

		Map<MatrixIndexes, Aggregator> aggregators = new ConcurrentHashMap<>();
		CompletableFuture<Void> pipeFuture = pipeOOC(qIn, cb -> {
			IndexedMatrixValue val = cb.get();
			MatrixIndexes key = new MatrixIndexes(val.getIndexes());
			Aggregator agg = aggregators.computeIfAbsent(key, k -> new Aggregator(reduce, emitCount));
			IndexedMatrixValue done = agg.insert(val);
			if(done != null) {
				aggregators.remove(key, agg);
				qOut.enqueue(done);
			}
		});

		qIn.start();
		return pipeFuture.thenRun(qOut::closeInput).exceptionally(err -> {
			qOut.propagateFailure(DMLRuntimeException.of(err));
			return null;
		});
	}

	private static class Aggregator {
		private final BiFunction<IndexedMatrixValue, IndexedMatrixValue, IndexedMatrixValue> _aggFn;
		private final int _numTiles;
		private IndexedMatrixValue _acc;
		private int _count;

		public Aggregator(BiFunction<IndexedMatrixValue, IndexedMatrixValue, IndexedMatrixValue> aggFn, int numTiles) {
			_aggFn = aggFn;
			_numTiles = numTiles;
		}

		public synchronized IndexedMatrixValue insert(IndexedMatrixValue imv) {
			_acc = _acc == null ? imv.copyValue() : _aggFn.apply(_acc, imv);
			_count++;
			if(_count == _numTiles) {
				IndexedMatrixValue out = _acc;
				_acc = null;
				return out;
			}
			return null;
		}
	}

	protected <T> CompletableFuture<Void> pipeOOC(OOCStream<T> queue, Consumer<OOCStream.QueueCallback<T>> consumer) {
		return pipeOOC(List.of(queue), (i, tmp) -> consumer.accept(tmp));
	}

	protected <T> CompletableFuture<Void> pipeOOC(List<OOCStream<T>> queues, BiConsumer<Integer, OOCStream.QueueCallback<T>> consumer) {
		return submitOOCTasks(queues, consumer, (i, tmp) -> {
			// Try to run as a predicate to prefer pipelining rather than fan-out
			if(ALLOW_PIPELINING && ForkJoinTask.getPool() == COMPUTE_EXECUTOR && TaskContext.canPipe()) {
				consumer.accept(i, tmp);
				return false;
			}
			return true;
		}, (i, tmp) -> {});
	}

	protected static final class ScanStep<R, C> {
		private final R _out;
		private final C _carry;

		protected ScanStep(R out, C carry) {
			_out = out;
			_carry = carry;
		}

		protected R getOut() {
			return _out;
		}

		protected C getCarry() {
			return _carry;
		}
	}

	/**
	 * Performs a sequential scan in a given order. This method is currently fully in-memory and thus should not yet
	 * be used for large sequences. TODO
	 * @param qIn the (unsorted) input stream
	 * @param qOut the target output stream
	 * @param seqFn a sequence function to define a unique order
	 * @param scanner the scanner function that takes the current sequence item and a carry object and returns output and next carry
	 * @param sequenceSize the sequence size
	 * @return
	 * @param <R> the return tile
	 * @param <C> the carry state
	 */
	protected <R, C> CompletableFuture<Void> scanOOC(OOCStream<IndexedMatrixValue> qIn, OOCStream<R> qOut,
		Function<IndexedMatrixValue, Long> seqFn,
		BiFunction<IndexedMatrixValue, C, ScanStep<R, C>> scanner, long sequenceSize) {
		if(sequenceSize <= 0)
			throw new DMLRuntimeException("Invalid ordered scan size: " + sequenceSize);

		addOutStream(qOut);
		TreeMap<Long, OOCStream.QueueCallback<IndexedMatrixValue>> pending = new TreeMap<>();
		long[] expected = new long[] {1L};
		Object[] carry = new Object[1];
		AtomicLong processed = new AtomicLong(0);

		CompletableFuture<Void> future = pipeOOC(qIn, cb -> {
			List<R> ready = new ArrayList<>();
			List<OOCStream.QueueCallback<IndexedMatrixValue>> processedCallbacks = new ArrayList<>();
			try {
				synchronized(pending) {
					OOCStream.QueueCallback<IndexedMatrixValue> pinned = cb.keepOpen();
					IndexedMatrixValue item = pinned.get();
					long seqIx = seqFn.apply(item);
					if(seqIx < 1 || seqIx > sequenceSize) {
						pinned.close();
						throw new DMLRuntimeException("Ordered scan index out of bounds: " + seqIx + "/" + sequenceSize);
					}

					OOCStream.QueueCallback<IndexedMatrixValue> prior = pending.put(seqIx, pinned);
					if(prior != null) {
						pending.put(seqIx, prior);
						pinned.close();
						throw new DMLRuntimeException("Duplicate ordered scan item for sequence index " + seqIx + ".");
					}

					while(pending.containsKey(expected[0])) {
						OOCStream.QueueCallback<IndexedMatrixValue> curCb = pending.remove(expected[0]);
						try {
							IndexedMatrixValue cur = curCb.get();
							@SuppressWarnings("unchecked")
							C agg = (C) carry[0];
							ScanStep<R, C> step = scanner.apply(cur, agg);
							if(step == null)
								throw new DMLRuntimeException("Ordered scan step must not be null.");
							R out = step.getOut();
							if(out == null)
								throw new DMLRuntimeException("Ordered scan output must not be null.");
							carry[0] = step.getCarry();
							ready.add(out);
							expected[0]++;
							processed.incrementAndGet();
						}
						finally {
							processedCallbacks.add(curCb);
						}
					}
				}

				for(R out : ready)
					qOut.enqueue(out);
			}
			finally {
				processedCallbacks.forEach(OOCStream.QueueCallback::close);
			}
		});

		return future.handle((r, err) -> {
			synchronized(pending) {
				if(err != null) {
					pending.values().forEach(OOCStream.QueueCallback::close);
					pending.clear();
					throw DMLRuntimeException.of(err);
				}

				if(processed.get() != sequenceSize || !pending.isEmpty()) {
					Object pendingKeys = pending.keySet().toString();
					pending.values().forEach(OOCStream.QueueCallback::close);
					pending.clear();
					throw new DMLRuntimeException(
						"Incomplete ordered scan processing. processed=" + processed.get() + ", expected="
							+ sequenceSize + ", pendingKeys=" + pendingKeys);
				}

				if(expected[0] != sequenceSize + 1) {
					pending.values().forEach(OOCStream.QueueCallback::close);
					pending.clear();
					throw new DMLRuntimeException("Missing ordered scan items: expected terminal index="
						+ (sequenceSize + 1) + ", seen=" + expected[0]);
				}
			}
			qOut.closeInput();
			return null;
		});
	}

	protected <T> CompletableFuture<Void> submitOOCTasks(final List<OOCStream<T>> queues,
		BiConsumer<Integer, OOCStream.QueueCallback<T>> consumer) {
		return submitOOCTasks(queues, consumer, null, null);
	}

	protected <T> CompletableFuture<Void> submitOOCTasks(final List<OOCStream<T>> queues,
		BiConsumer<Integer, OOCStream.QueueCallback<T>> consumer,
		BiFunction<Integer, OOCStream.QueueCallback<T>, Boolean> predicate,
		BiConsumer<Integer, OOCStream.QueueCallback<T>> onNotProcessed) {
		if(_streamContext == null)
			_streamContext = new StreamContext(_callerId, getExtendedOpcode());
		return OOCInstructionUtils.submitOOCTasks(queues, consumer, predicate, onNotProcessed, _streamContext);
	}

	protected <T> CompletableFuture<Void> submitOOCTasks(OOCStream<T> queue,
		Consumer<OOCStream.QueueCallback<T>> consumer) {
		return submitOOCTasks(List.of(queue), (i, tmp) -> consumer.accept(tmp), null, null);
	}

	protected <T> CompletableFuture<Void> submitOOCTasks(OOCStream<T> queue,
		Consumer<OOCStream.QueueCallback<T>> consumer, Function<OOCStream.QueueCallback<T>, Boolean> predicate,
		BiConsumer<Integer, OOCStream.QueueCallback<T>> onNotProcessed) {
		return submitOOCTasks(List.of(queue), (i, tmp) -> consumer.accept(tmp), (i, tmp) -> predicate.apply(tmp),
			onNotProcessed);
	}

	/**
	 * Tracks blocks and their counts to enable early emission
	 * once all blocks for a given index are processed.
	 */
	public static class OOCMatrixBlockTracker {
		private final long _emitThreshold;
		private final HashMap<Long, MatrixBlock> _blocks;
		private final HashMap<Long, Integer> _cnts;

		public OOCMatrixBlockTracker(long emitThreshold) {
			_emitThreshold = emitThreshold;
			_blocks = new HashMap<>();
			_cnts = new HashMap<>();
		}

		/**
		 * Adds or updates a block for the given index and updates its internal count.
		 * @param idx   block index
		 * @param block MatrixBlock
		 * @return true if the block count reached the threshold (ready to emit), false otherwise
		 */
		public boolean putAndIncrementCount(Long idx, MatrixBlock block) {
			_blocks.put(idx, block);
			int newCnt = _cnts.getOrDefault(idx, 0) + 1;
			if( newCnt < _emitThreshold )
				_cnts.put(idx, newCnt);
			return newCnt == _emitThreshold;
		}

		public boolean incrementCount(Long idx) {
			int newCnt = _cnts.get(idx) + 1;
			if( newCnt < _emitThreshold )
				_cnts.put(idx, newCnt);
			return newCnt == _emitThreshold;
		}

		public void putAndInitCount(Long idx, MatrixBlock block) {
			_blocks.put(idx, block);
			_cnts.put(idx, 0);
		}

		public MatrixBlock get(Long idx) {
			return _blocks.get(idx);
		}

		public void remove(Long idx) {
			_blocks.remove(idx);
			_cnts.remove(idx);
		}
	}
}
