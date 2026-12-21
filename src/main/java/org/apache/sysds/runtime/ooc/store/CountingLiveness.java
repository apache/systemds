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

package org.apache.sysds.runtime.ooc.store;

import java.util.Arrays;
import java.util.concurrent.atomic.AtomicIntegerArray;

public final class CountingLiveness implements MaterializedStore.Liveness {
	private final int[] _indexes;
	private volatile AtomicIntegerArray _remaining;
	private volatile AtomicIntegerArray _reservable;

	public CountingLiveness(int size, int count) {
		this(size, count, null);
	}

	public CountingLiveness(int[] indexes, int count) {
		this(indexes.length, count, indexes.clone());
		for(int i = 0; i < indexes.length; i++) {
			if(indexes[i] < 0 || i > 0 && indexes[i - 1] >= indexes[i])
				throw new IllegalArgumentException("Indices must be nonnegative and strictly increasing");
		}
	}

	private CountingLiveness(int size, int count, int[] indexes) {
		if(size < 0 || count < 0)
			throw new IllegalArgumentException("Invalid args: size=" + size + ", count=" + count);
		_indexes = indexes;
		_remaining = new AtomicIntegerArray(size);
		_reservable = new AtomicIntegerArray(size);
		for(int i = 0; i < size; i++) {
			_remaining.set(i, count);
			_reservable.set(i, count);
		}
	}

	@Override
	public boolean needs(int index) {
		AtomicIntegerArray remaining = _remaining;
		int slot = position(index);
		return remaining != null && slot >= 0 && slot < remaining.length() && remaining.get(slot) > 0;
	}

	@Override
	public void consumed(int index) {
		AtomicIntegerArray remaining = _remaining;
		int slot = position(index);
		if(remaining != null && slot >= 0 && slot < remaining.length())
			decrement(remaining, slot);
	}

	@Override
	public boolean reserve(int index) {
		AtomicIntegerArray reservable = _reservable;
		int slot = position(index);
		return reservable != null && slot >= 0 && slot < reservable.length() && decrement(reservable, slot);
	}

	@Override
	public void unreserve(int index) {
		AtomicIntegerArray reservable = _reservable;
		int slot = position(index);
		if(reservable != null && slot >= 0 && slot < reservable.length())
			reservable.incrementAndGet(slot);
	}

	@Override
	public void release() {
		_remaining = null;
		_reservable = null;
	}

	private int position(int index) {
		return _indexes == null ? index : Arrays.binarySearch(_indexes, index);
	}

	private static boolean decrement(AtomicIntegerArray counters, int index) {
		while(true) {
			int current = counters.get(index);
			if(current <= 0)
				return false;
			if(counters.compareAndSet(index, current, current - 1))
				return true;
		}
	}
}
