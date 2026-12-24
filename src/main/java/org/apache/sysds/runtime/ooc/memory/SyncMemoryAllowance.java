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

package org.apache.sysds.runtime.ooc.memory;

import java.util.Queue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutionException;

import org.apache.sysds.api.DMLScript;
import org.apache.sysds.conf.ConfigurationManager;
import org.apache.sysds.conf.DMLConfig;
import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.ooc.util.SerialRunner;
import org.apache.sysds.utils.Statistics;
import org.apache.sysds.utils.stats.InfrastructureAnalyzer;

/**
 * Per-operator memory allowance over a {@link GlobalMemoryBroker} tracking:
 * <ul>
 * <li>{@code _usedBytes}: broker-backed bytes currently held (active task memory + undelivered resident output).</li>
 * <li>{@code _undeliveredBytes}: subset of {@code _usedBytes} belonging to closed task budgets awaiting consumers.</li>
 * <li>{@code _parkedBytes}: off-broker deferred backpressure credits (parked handles).</li>
 * </ul>
 * Active task memory is {@code max(0, _usedBytes - _undeliveredBytes)}; total backpressure credit is
 * {@code _undeliveredBytes + _parkedBytes}; per-operator footprint {@code _usedBytes + _parkedBytes} is bounded by
 * {@code _consumptionLimit}. An optional permanent {@code _floorBytes} is pre-reserved on the broker at construction
 * so dedicated loaders always make forward progress under broker contention.
 */
public class SyncMemoryAllowance implements MemoryAllowance {
	private final GlobalMemoryBroker _broker;
	private final long _activeTaskShare;
	private final boolean _limitPassive;
	private final long _consumptionLimit;
	private final long _floorBytes;
	private final Queue<ReservationWaiter> _reservationWaiters;
	private final Queue<ReservationWaiter> _taskWaiters;
	private final SerialRunner _reservationDrainer;

	private volatile long _usedBytes;
	private volatile long _undeliveredBytes;
	private volatile long _parkedBytes;
	private volatile boolean _shutdown;
	private volatile boolean _destroyed;

	private long _reportedActive;

	public SyncMemoryAllowance(GlobalMemoryBroker broker) {
		this(broker, Long.MAX_VALUE, 0);
	}

	public SyncMemoryAllowance(GlobalMemoryBroker broker, long consumptionLimit) {
		this(broker, consumptionLimit, 0);
	}

	public SyncMemoryAllowance(GlobalMemoryBroker broker, long consumptionLimit, long floorBytes) {
		if(consumptionLimit < 0)
			throw new IllegalArgumentException("Consumption limit must not be negative: " + consumptionLimit);
		if(floorBytes < 0)
			throw new IllegalArgumentException("Floor bytes must not be negative: " + floorBytes);
		_broker = broker;
		int share = ConfigurationManager.getDMLConfig().getIntValue(DMLConfig.OOC_MEM_TASK_SHARE);
		_activeTaskShare = broker == GlobalMemoryBroker.get() && share > 0 ?
			GlobalMemoryBroker.get().getAllowedMemory() / share : Long.MAX_VALUE;
		_limitPassive = ConfigurationManager.getDMLConfig().getBooleanValue(DMLConfig.OOC_MEM_BACKPRESSURE);
		_consumptionLimit = Math.min(consumptionLimit, broker.getAllowedMemory());
		_floorBytes = Math.min(floorBytes, _consumptionLimit);
		_reservationWaiters = new ConcurrentLinkedQueue<>();
		_taskWaiters = new ConcurrentLinkedQueue<>();
		_reservationDrainer = new SerialRunner(this::drainAllWaiters);
		if(_floorBytes > 0)
			broker.reserveFloor(_floorBytes);
		broker.attachAllowance(this);
	}

	@Override
	public long getConsumptionLimit() {
		return _consumptionLimit;
	}

	public long getFloorMemory() {
		return _floorBytes;
	}

	@Override
	public boolean tryReserve(long bytes) {
		if(bytes < 0)
			throw new IllegalArgumentException("Cannot reserve negative bytes: " + bytes);
		if(bytes > _consumptionLimit)
			throw new IllegalArgumentException(
				"Cannot reserve " + bytes + " bytes with a consumption limit of " + _consumptionLimit);
		synchronized(this) {
			if(_shutdown || _destroyed || _usedBytes + _parkedBytes + bytes > _consumptionLimit)
				return false;
			if(bytes == 0)
				return true;
			long prevAbove = Math.max(0L, _usedBytes - _floorBytes);
			long nextAbove = Math.max(0L, (_usedBytes + bytes) - _floorBytes);
			long extra = nextAbove - prevAbove;
			if(extra == 0) {
				_usedBytes += bytes;
				reportActiveLocked();
				return true;
			}
			if(!_broker.tryAllocate(prevAbove, extra))
				return false;
			_usedBytes += bytes;
			reportActiveLocked();
			return true;
		}
	}

	@Override
	public boolean tryReserveTask(long bytes) {
		if(bytes < 0)
			throw new IllegalArgumentException("Cannot reserve negative bytes: " + bytes);
		return bytes == 0 || canAdmitTask(bytes, true) && tryReserve(bytes);
	}

	@Override
	public void reserveBlocking(long bytes) {
		try {
			reserveAsync(bytes).get();
		}
		catch(InterruptedException e) {
			Thread.currentThread().interrupt();
			throw new DMLRuntimeException(e);
		}
		catch(ExecutionException e) {
			throw DMLRuntimeException.of(e.getCause());
		}
	}

	@Override
	public CompletableFuture<Void> reserveAsync(long bytes) {
		return reserveAsyncInternal(bytes, false);
	}

	@Override
	public CompletableFuture<Void> reserveTaskAsync(long bytes) {
		return reserveAsyncInternal(bytes, true);
	}

	@Override
	public void release(long bytes) {
		if(bytes < 0)
			throw new IllegalArgumentException("Cannot release negative bytes: " + bytes);
		boolean notifyBroker;
		boolean drainSelf;
		synchronized(this) {
			if(_usedBytes < bytes) {
				throw new IllegalArgumentException("Memory allowance underflow in " + getClass().getSimpleName()
					+ ": release=" + bytes + ", used=" + _usedBytes + ", limit=" + _consumptionLimit
					+ ", shutdown=" + _shutdown + ", destroyed=" + _destroyed);
			}
			long prevAbove = Math.max(0L, _usedBytes - _floorBytes);
			_usedBytes -= bytes;
			long nextAbove = Math.max(0L, _usedBytes - _floorBytes);
			long brokerFree = prevAbove - nextAbove;
			boolean releaseHolder = !_shutdown && prevAbove > 0 && nextAbove == 0;
			boolean destroy = _shutdown && _usedBytes == 0 && !_destroyed;
			if(destroy) {
				_destroyed = true;
				brokerFree += _floorBytes;
			}
			reportActiveLocked();
			notifyBroker = _broker.free(this, brokerFree, releaseHolder, destroy);
			drainSelf = canWakeWaiterLocked();
		}
		if(notifyBroker)
			_broker.notifyReservationWaiters();
		if(drainSelf)
			requestReservationDrain();
	}

	@Override
	public long getUsedMemory() {
		return _usedBytes;
	}

	@Override
	public void addPassiveMemory(long bytes) {
		if(bytes < 0)
			throw new IllegalArgumentException("Cannot add negative passive memory: " + bytes);
		if(bytes == 0)
			return;
		boolean drain;
		synchronized(this) {
			_undeliveredBytes += bytes;
			reportActiveLocked();
			drain = canWakeWaiterLocked();
		}
		// A finished task turns its output passive: waiting tasks may now fit the active bound.
		if(drain)
			requestReservationDrain();
	}

	@Override
	public void removePassiveMemory(long bytes) {
		if(bytes < 0)
			throw new IllegalArgumentException("Cannot remove negative passive memory: " + bytes);
		if(bytes == 0)
			return;
		boolean drain;
		synchronized(this) {
			// Signed delta: a consumer may release a closed budget's output before close() adds it.
			_undeliveredBytes -= bytes;
			reportActiveLocked();
			drain = canWakeWaiterLocked();
		}
		if(drain)
			requestReservationDrain();
	}

	@Override
	public long getPassiveMemory() {
		return Math.max(0, _undeliveredBytes) + _parkedBytes;
	}

	@Override
	public void addParkedMemory(long bytes) {
		if(bytes < 0)
			throw new IllegalArgumentException("Parked memory must not be negative: " + bytes);
		if(bytes == 0)
			return;
		synchronized(this) {
			_parkedBytes += bytes;
		}
	}

	@Override
	public void removeParkedMemory(long bytes) {
		if(bytes < 0)
			throw new IllegalArgumentException("Parked memory must not be negative: " + bytes);
		if(bytes == 0)
			return;
		boolean drain;
		synchronized(this) {
			if(bytes > _parkedBytes)
				throw new IllegalArgumentException("Parked memory underflow: " + bytes + " / " + _parkedBytes);
			_parkedBytes -= bytes;
			drain = canWakeWaiterLocked();
		}
		if(drain)
			requestReservationDrain();
	}

	@Override
	public long getActiveMemory() {
		return Math.max(0, _usedBytes - Math.max(0, _undeliveredBytes));
	}

	@Override
	public GlobalMemoryBroker getBroker() {
		return _broker;
	}

	@Override
	public void shutdown() {
		boolean releaseHolder;
		boolean destroy;
		synchronized(this) {
			if(_shutdown || _destroyed)
				return;
			_shutdown = true;
			releaseHolder = _usedBytes > _floorBytes;
			destroy = _usedBytes == 0;
			long releaseBytes = destroy ? _floorBytes : 0L;
			if(destroy) {
				_destroyed = true;
				reportActiveLocked();
			}
			_broker.onAllowanceShutdown(this, releaseBytes, releaseHolder, destroy);
		}
		IllegalStateException ex = new IllegalStateException("Cannot reserve memory on closed allowance.");
		ReservationWaiter waiter;
		while((waiter = _reservationWaiters.poll()) != null)
			waiter.future.completeExceptionally(ex);
		while((waiter = _taskWaiters.poll()) != null)
			waiter.future.completeExceptionally(ex);
		_broker.notifyReservationWaiters();
	}

	@Override
	public String debugState() {
		synchronized(this) {
			return "id=" + System.identityHashCode(this) + " used=" + _usedBytes
				+ " passive=" + getPassiveMemory() + " parked=" + _parkedBytes + " limit=" + _consumptionLimit
				+ (_floorBytes > 0 ? " floor=" + _floorBytes : "")
				+ " waiters=" + _reservationWaiters.size() + " taskWaiters=" + _taskWaiters.size()
				+ (_shutdown ? " shutdown" : "");
		}
	}

	@Override
	public boolean isShutdown() {
		return _shutdown || _destroyed;
	}

	void onBrokerMemoryAvailable() {
		if(hasReservationWaiters() && !_shutdown && !_destroyed)
			requestReservationDrain();
	}

	boolean hasReservationWaiters() {
		return !_reservationWaiters.isEmpty() || !_taskWaiters.isEmpty();
	}

	private CompletableFuture<Void> reserveAsyncInternal(long bytes, boolean task) {
		if(bytes < 0)
			throw new IllegalArgumentException("Cannot reserve negative bytes: " + bytes);
		if(bytes == 0)
			return CompletableFuture.completedFuture(null);
		if(bytes > _consumptionLimit)
			return CompletableFuture.failedFuture(new IllegalArgumentException(
				"Cannot reserve " + bytes + " bytes with a consumption limit of " + _consumptionLimit));
		if(_shutdown || _destroyed)
			return CompletableFuture.failedFuture(new IllegalStateException("Cannot reserve memory on closed allowance."));
		if(_reservationWaiters.isEmpty() && (!task || _taskWaiters.isEmpty())
			&& (task ? tryReserveTask(bytes) : tryReserve(bytes)))
			return CompletableFuture.completedFuture(null);
		Queue<ReservationWaiter> queue = task ? _taskWaiters : _reservationWaiters;
		CompletableFuture<Void> future = new CompletableFuture<>();
		ReservationWaiter waiter = new ReservationWaiter(bytes, future);
		queue.add(waiter);
		if((_shutdown || _destroyed) && queue.remove(waiter)) {
			future.completeExceptionally(new IllegalStateException("Cannot reserve memory on closed allowance."));
			return future;
		}
		requestReservationDrain();
		return future;
	}

	private boolean canWakeWaiterLocked() {
		if(_shutdown || _destroyed)
			return false;
		if(!_reservationWaiters.isEmpty())
			return true;
		ReservationWaiter waiter = _taskWaiters.peek();
		return waiter != null && canAdmitTask(waiter.bytes, false);
	}

	private void requestReservationDrain() {
		_reservationDrainer.run();
	}

	private void drainAllWaiters() {
		boolean brokerBlocked = drainWaitersOnce(_reservationWaiters, false);
		if(!brokerBlocked)
			brokerBlocked = drainWaitersOnce(_taskWaiters, true);
		if(!brokerBlocked)
			_broker.clearWaiting(this);
	}

	private boolean drainWaitersOnce(Queue<ReservationWaiter> queue, boolean task) {
		while(true) {
			if(_shutdown || _destroyed || (task && !_reservationWaiters.isEmpty()))
				return false;
			ReservationWaiter waiter = queue.peek();
			if(waiter == null || (task && !canAdmitTask(waiter.bytes, true)))
				return false;
			boolean admitted;
			try {
				admitted = tryReserve(waiter.bytes);
				if(!admitted) {
					// Register before rechecking so a concurrent release cannot slip between miss and markWaiting.
					_broker.markWaiting(this);
					admitted = tryReserve(waiter.bytes);
				}
			}
			catch(Throwable t) {
				queue.remove(waiter);
				waiter.future.completeExceptionally(t);
				continue;
			}
			if(!admitted)
				return true;
			if(queue.remove(waiter))
				waiter.future.complete(null);
			else
				release(waiter.bytes);
		}
	}

	private boolean canAdmitTask(long bytes, boolean countRefusal) {
		long parallelism = InfrastructureAnalyzer.getLocalParallelism();
		long active = getActiveMemory();
		// One task per worker plus 2 queued lookahead tasks, and at most a share of the broker (at least two tasks).
		long activeLimit = saturatedMultiply(parallelism + 2, bytes);
		activeLimit = Math.min(activeLimit, Math.max(saturatedMultiply(2, bytes), _activeTaskShare));
		if(active > activeLimit - bytes)
			return false;
		if(!_limitPassive || getPassiveMemory() < saturatedMultiply(2, Math.max(active, bytes)))
			return true;
		if(countRefusal && DMLScript.OOC_STATISTICS)
			Statistics.incrementOOCBackpressureRefusal();
		return false;
	}

	private void reportActiveLocked() {
		long active = _destroyed ? 0 : getActiveMemory();
		if(active != _reportedActive) {
			_broker.addActiveMemory(active - _reportedActive, (active > 0 ? 1 : 0) - (_reportedActive > 0 ? 1 : 0));
			_reportedActive = active;
		}
	}

	private static long saturatedMultiply(long left, long right) {
		return left == 0 || right <= Long.MAX_VALUE / left ? left * right : Long.MAX_VALUE;
	}

	private record ReservationWaiter(long bytes, CompletableFuture<Void> future) {
	}
}
