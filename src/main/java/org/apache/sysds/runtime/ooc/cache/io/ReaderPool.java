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

package org.apache.sysds.runtime.ooc.cache.io;

import java.io.Closeable;
import java.io.IOException;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedDeque;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Predicate;

import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.io.IOUtilFunctions;

/** Per-key pool of closeable readers with a shared cap on retained off-heap direct buffers. */
final class ReaderPool<K, R extends Closeable> {
	private static final long MAX_SINGLE_RETAINED_DIRECT_BYTES = 8L * 1024 * 1024;
	private static final long MIN_POOLED_DIRECT_BYTES = 16L * 1024 * 1024;
	private static final long MAX_POOLED_DIRECT_BYTES = 128L * 1024 * 1024;

	interface TrimmableReader {
		long retainedDirectBytes();

		void releaseDirectBuffer();
	}

	@FunctionalInterface
	interface Opener<K, R> {
		R open(K key) throws IOException;
	}

	@FunctionalInterface
	interface ReaderAction<R, T> {
		T run(R reader) throws IOException;
	}

	private final int _maxPooled;
	private final long _maxPooledDirectBytes;
	private final Opener<K, R> _opener;
	private final Predicate<K> _stillValid;
	private final ConcurrentHashMap<K, ConcurrentLinkedDeque<R>> _pools = new ConcurrentHashMap<>();
	private final AtomicInteger _pooled = new AtomicInteger();
	private final AtomicLong _retainedDirectBytes = new AtomicLong();

	ReaderPool(int maxPooled, Opener<K, R> opener) {
		this(maxPooled, opener, key -> true);
	}

	ReaderPool(int maxPooled, Opener<K, R> opener, Predicate<K> stillValid) {
		_maxPooled = maxPooled;
		long scaled = Runtime.getRuntime().maxMemory() / 24;
		_maxPooledDirectBytes = Math.min(MAX_POOLED_DIRECT_BYTES, Math.max(MIN_POOLED_DIRECT_BYTES, scaled));
		_opener = opener;
		_stillValid = stillValid;
	}

	R borrow(K key) {
		ConcurrentLinkedDeque<R> pool = _pools.get(key);
		if(pool != null) {
			R reader = pool.pollLast();
			if(reader != null) {
				_pooled.decrementAndGet();
				if(reader instanceof TrimmableReader trimmable) {
					long retained = trimmable.retainedDirectBytes();
					if(retained > 0)
						_retainedDirectBytes.addAndGet(-retained);
				}
				return reader;
			}
		}
		try {
			return _opener.open(key);
		}
		catch(IOException e) {
			throw new DMLRuntimeException(e);
		}
	}

	<T> T withReader(K key, ReaderAction<R, T> action) {
		R reader = borrow(key);
		boolean reusable = false;
		try {
			T result = action.run(reader);
			reusable = true;
			return result;
		}
		catch(IOException e) {
			throw new DMLRuntimeException(e);
		}
		finally {
			release(key, reader, reusable);
		}
	}

	void release(K key, R reader, boolean reusable) {
		if(!reusable || _pooled.get() >= _maxPooled || !_stillValid.test(key)) {
			IOUtilFunctions.closeSilently(reader);
			return;
		}
		if(reader instanceof TrimmableReader trimmable) {
			long bytes = trimmable.retainedDirectBytes();
			if(bytes > MAX_SINGLE_RETAINED_DIRECT_BYTES
				|| _retainedDirectBytes.get() + bytes > _maxPooledDirectBytes)
				trimmable.releaseDirectBuffer();
			else if(bytes > 0)
				_retainedDirectBytes.addAndGet(bytes);
		}
		_pools.computeIfAbsent(key, k -> new ConcurrentLinkedDeque<>()).addLast(reader);
		_pooled.incrementAndGet();
	}

	void close(K key) {
		ConcurrentLinkedDeque<R> pool = _pools.remove(key);
		if(pool == null)
			return;
		for(R reader; (reader = pool.pollLast()) != null;) {
			_pooled.decrementAndGet();
			if(reader instanceof TrimmableReader trimmable) {
				long retained = trimmable.retainedDirectBytes();
				if(retained > 0)
					_retainedDirectBytes.addAndGet(-retained);
			}
			IOUtilFunctions.closeSilently(reader);
		}
	}

	void closeAll() {
		for(K key : _pools.keySet())
			close(key);
	}
}
