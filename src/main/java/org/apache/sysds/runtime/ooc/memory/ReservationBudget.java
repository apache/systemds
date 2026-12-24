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

import java.util.concurrent.CompletableFuture;

import org.apache.commons.logging.Log;
import org.apache.commons.logging.LogFactory;

public final class ReservationBudget implements MemoryAllowance, AutoCloseable {
	private static final Log LOG = LogFactory.getLog(ReservationBudget.class.getName());

	private final MemoryAllowance _parent;

	private long _outstanding;
	private long _available;
	private boolean _closed;
	private boolean _reusable;
	private CompletableFuture<Void> _completion;

	public ReservationBudget(MemoryAllowance parent, long bytes) {
		if(parent == null)
			throw new NullPointerException("parent");
		if(bytes < 0)
			throw new IllegalArgumentException("Budget must not be negative: " + bytes);
		_parent = parent;
		_outstanding = bytes;
		_available = bytes;
	}

	public synchronized CompletableFuture<Void> completion() {
		if(_closed && _outstanding == 0)
			return CompletableFuture.completedFuture(null);
		if(_completion == null)
			_completion = new CompletableFuture<>();
		return _completion;
	}

	public synchronized ReservationBudget enableReuse() {
		if(_closed)
			throw new IllegalStateException("Cannot enable reuse of a closed budget.");
		_reusable = true;
		return this;
	}

	public synchronized ReservationBudget split(long bytes) {
		checkNonNegative(bytes);
		if(!consume(bytes))
			throw insufficientBudget(bytes);
		_outstanding -= bytes;
		return new ReservationBudget(_parent, bytes);
	}

	@Override
	public synchronized boolean tryReserve(long bytes) {
		checkNonNegative(bytes);
		return bytes == 0 || consume(bytes);
	}

	/**
	 * Reserves memory already admitted to this task.
	 */
	@Override
	public synchronized void reserveBlocking(long bytes) {
		checkNonNegative(bytes);
		if(bytes > 0 && !consume(bytes))
			throw insufficientBudget(bytes);
	}

	@Override
	public synchronized CompletableFuture<Void> reserveAsync(long bytes) {
		checkNonNegative(bytes);
		if(bytes == 0 || consume(bytes))
			return CompletableFuture.completedFuture(null);
		return CompletableFuture.failedFuture(insufficientBudget(bytes));
	}

	@Override
	public void release(long bytes) {
		checkNonNegative(bytes);
		if(bytes == 0)
			return;
		boolean releaseParent;
		boolean releasePassive;
		CompletableFuture<Void> completion;
		synchronized(this) {
			long used = _outstanding - _available;
			if(bytes > used)
				throw new IllegalStateException("Cannot release " + bytes + " bytes from a budget using " + used);
			releaseParent = _closed || !_reusable;
			releasePassive = _closed;
			if(releaseParent)
				_outstanding -= bytes;
			else
				_available += bytes;
			completion = _closed && _outstanding == 0 ? _completion : null;
		}
		if(releasePassive)
			_parent.removePassiveMemory(bytes);
		if(releaseParent)
			_parent.release(bytes);
		if(completion != null)
			completion.complete(null);
	}

	@Override
	public synchronized long getUsedMemory() {
		return _outstanding - _available;
	}

	public synchronized long getGrantedMemory() {
		return _outstanding;
	}

	@Override
	public void addParkedMemory(long bytes) {
		_parent.addParkedMemory(bytes);
	}

	@Override
	public void removeParkedMemory(long bytes) {
		_parent.removeParkedMemory(bytes);
	}

	@Override
	public GlobalMemoryBroker getBroker() {
		return _parent.getBroker();
	}

	@Override
	public MemoryAllowance rootAllowance() {
		return _parent.rootAllowance();
	}

	@Override
	public long getConsumptionLimit() {
		return _parent.getConsumptionLimit();
	}

	@Override
	public void shutdown() {
		close();
	}

	@Override
	public synchronized boolean isShutdown() {
		return _closed || _parent.isShutdown();
	}

	@Override
	public void close() {
		long released;
		long passive;
		CompletableFuture<Void> completion;
		synchronized(this) {
			if(_closed)
				return;
			_closed = true;
			released = _available;
			_available = 0;
			_outstanding -= released;
			passive = _outstanding;
			completion = _outstanding == 0 ? _completion : null;
		}
		_parent.addPassiveMemory(passive);
		if(released > 0)
			_parent.release(released);
		if(completion != null)
			completion.complete(null);
	}

	private boolean consume(long bytes) {
		if(_closed)
			return false;
		if(_available >= bytes) {
			_available -= bytes;
			return true;
		}
		return false;
	}

	private void warnInsufficient(long requested, long available) {
		LOG.warn("OOC task budget underestimated: requested " + requested + " bytes with " + available
			+ " bytes remaining (shortfall " + (requested - available)
			+ "). Primitive admission must reserve sufficient memory before execution.");
	}

	private synchronized IllegalStateException insufficientBudget(long bytes) {
		if(!_closed)
			warnInsufficient(bytes, _available);
		return new IllegalStateException(
			"Cannot reserve " + bytes + " bytes from a budget with " + _available + " bytes available"
				+ " [closed=" + _closed + ", granted=" + _outstanding + "]");
	}

	private static void checkNonNegative(long bytes) {
		if(bytes < 0)
			throw new IllegalArgumentException("Bytes must not be negative: " + bytes);
	}
}
