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

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.LongAdder;

import org.apache.sysds.api.DMLScript;
import org.apache.sysds.conf.ConfigurationManager;
import org.apache.sysds.conf.DMLConfig;
import org.apache.sysds.utils.Statistics;

public class GlobalMemoryBroker {
	private static final long MIN_BROKER_BYTES = 64L * 1024 * 1024;
	private static final long DEFAULT_STRICT_FREE_BYTES = 100L * 1024 * 1024; // absolute cap for small brokers
	private static final double DEFAULT_STRICT_FRACTION = 0.85;

	private static volatile GlobalMemoryBroker BROKER; // main broker

	private final long _allowedBytes;
	private final long _strictFreeBytes;
	private final LongAdder _activeBytes = new LongAdder();
	private final AtomicInteger _activeAllowances = new AtomicInteger();
	private final CopyOnWriteArrayList<SyncMemoryAllowance> _allowances = new CopyOnWriteArrayList<>();
	private final Set<SyncMemoryAllowance> _waitingAllowances = ConcurrentHashMap.newKeySet();

	private long _usedBytes;
	private int _holders;
	private BrokerMode _brokerMode = BrokerMode.RELAXED;

	public GlobalMemoryBroker(long allowedBytes) {
		this(allowedBytes, DEFAULT_STRICT_FREE_BYTES, DEFAULT_STRICT_FRACTION);
	}

	public GlobalMemoryBroker(long allowedBytes, long strictFreeBytes, double strictFraction) {
		_allowedBytes = allowedBytes;
		_strictFreeBytes = Math.max(strictFreeBytes, (long) (allowedBytes * (1 - strictFraction)));
	}

	public static GlobalMemoryBroker get() {
		GlobalMemoryBroker broker = BROKER;
		if(broker == null) {
			synchronized(GlobalMemoryBroker.class) {
				if(BROKER == null)
					BROKER = new GlobalMemoryBroker(brokerBytes());
				broker = BROKER;
			}
		}
		return broker;
	}

	public static GlobalMemoryBroker getIfInitialized() {
		return BROKER;
	}

	public long getAllowedMemory() {
		return _allowedBytes;
	}

	/** Active (admitted, unfinished) bytes of all allowances on this broker. */
	public long getActiveMemory() {
		return _activeBytes.sum();
	}

	public synchronized long getUsedMemory() {
		return _usedBytes;
	}

	public synchronized boolean isStrictMode() {
		return _brokerMode == BrokerMode.STRICT;
	}

	public synchronized long getFairShare(long taskBytes) {
		return getFairShareFloored(taskBytes);
	}

	public String describeAllowances() {
		List<SyncMemoryAllowance> holders = new ArrayList<>();
		for(SyncMemoryAllowance allowance : _allowances)
			if(allowance.getUsedMemory() > 0)
				holders.add(allowance);
		holders.sort(Comparator.comparingLong(SyncMemoryAllowance::getUsedMemory).reversed());
		StringBuilder sb = new StringBuilder(holders.size() + " allowance(s) holding, of " + _allowances.size()
			+ " attached:");
		for(SyncMemoryAllowance allowance : holders)
			sb.append("\n   ").append(allowance.getClass().getSimpleName()).append('@')
				.append(System.identityHashCode(allowance)).append(" used=").append(allowance.getUsedMemory())
				.append(" limit=").append(allowance.getConsumptionLimit()).append(" shutdown=")
				.append(allowance.isShutdown());
		return sb.toString();
	}

	void attachAllowance(SyncMemoryAllowance allowance) {
		_allowances.add(allowance);
	}

	synchronized void reserveFloor(long bytes) {
		if(bytes <= 0)
			return;
		if(_usedBytes + bytes > _allowedBytes)
			throw new IllegalStateException(
				"Cannot reserve floor " + bytes + " bytes: broker has " + (_allowedBytes - _usedBytes) + " free");
		_usedBytes += bytes;
		updateMode();
	}

	void addActiveMemory(long delta, int activeAllowancesDelta) {
		_activeBytes.add(delta);
		int allowances = activeAllowancesDelta == 0 ? _activeAllowances.get() :
			_activeAllowances.addAndGet(activeAllowancesDelta);
		if(DMLScript.OOC_STATISTICS && this == BROKER)
			Statistics.maxOOCActiveTasks(_activeBytes.sum(), allowances);
	}

	boolean tryAllocate(long currentUsed, long bytes) {
		boolean granted = false;
		long usedAfter;
		synchronized(this) {
			long free = _allowedBytes - _usedBytes;
			if(free >= bytes && (_brokerMode != BrokerMode.STRICT || currentUsed < getFairShareFloored(bytes))) {
				_usedBytes += bytes;
				if(currentUsed == 0 && bytes > 0)
					_holders++;
				granted = true;
			}
			usedAfter = _usedBytes;
			updateMode();
		}
		if(DMLScript.OOC_STATISTICS && bytes > 0) {
			if(granted)
				Statistics.maxOOCOperatorBytes(usedAfter);
			else
				Statistics.incrementOOCBrokerRejection();
		}
		return granted;
	}

	boolean free(SyncMemoryAllowance allowance, long bytes, boolean releaseHolder, boolean destroy) {
		synchronized(this) {
			_usedBytes -= bytes;
			if(releaseHolder)
				_holders--;
			if(destroy)
				_allowances.remove(allowance);
			boolean modeChanged = updateMode();
			return bytes > 0 || modeChanged || destroy;
		}
	}

	void onAllowanceShutdown(SyncMemoryAllowance allowance, long releaseBytes, boolean releaseHolder, boolean destroy) {
		synchronized(this) {
			_usedBytes -= releaseBytes;
			if(releaseHolder)
				_holders--;
			if(destroy)
				_allowances.remove(allowance);
			updateMode();
		}
		_waitingAllowances.remove(allowance);
	}

	void markWaiting(SyncMemoryAllowance allowance) {
		_waitingAllowances.add(allowance);
	}

	void clearWaiting(SyncMemoryAllowance allowance) {
		_waitingAllowances.remove(allowance);
	}

	void notifyReservationWaiters() {
		if(_waitingAllowances.isEmpty())
			return;
		for(SyncMemoryAllowance sync : _waitingAllowances)
			sync.onBrokerMemoryAvailable();
	}

	private boolean updateMode() {
		long free = _allowedBytes - _usedBytes;
		BrokerMode newMode = free > _strictFreeBytes ? BrokerMode.RELAXED : BrokerMode.STRICT;
		if(newMode == _brokerMode)
			return false;
		if(DMLScript.OOC_STATISTICS && newMode == BrokerMode.STRICT)
			Statistics.enterOOCBrokerStrictMode();
		else if(DMLScript.OOC_STATISTICS && _brokerMode == BrokerMode.STRICT)
			Statistics.exitOOCBrokerStrictMode();
		_brokerMode = newMode;
		return true;
	}

	/**
	 * The fair share caps how far one allowance may run ahead of the others in STRICT mode.
	 */
	private long getFairShareFloored(long taskBytes) {
		long equal = _allowedBytes / Math.max(1, _holders);
		long floor = taskBytes > Long.MAX_VALUE / 2 ? Long.MAX_VALUE : 2L * taskBytes;
		return Math.min(_allowedBytes, Math.max(equal, floor));
	}

	private static long brokerBytes() {
		DMLConfig conf = ConfigurationManager.getDMLConfig();
		long heap = Runtime.getRuntime().maxMemory();
		long max = conf.getLongValue(DMLConfig.OOC_MEM_BROKER_MAX);
		long bytes = Math.max(MIN_BROKER_BYTES, (long) (heap * conf.getDoubleValue(DMLConfig.OOC_MEM_BROKER_FRACTION)));
		return max < 0 ? bytes : Math.min(bytes, Math.max(MIN_BROKER_BYTES, max));
	}

	private enum BrokerMode {
		RELAXED, STRICT
	}
}
