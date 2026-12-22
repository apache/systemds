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

package org.apache.sysds.runtime.ooc.cache;

import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReferenceArray;
import java.util.function.Consumer;

public final class PagedBlockTable<T> {
	private static final int DEFAULT_PAGE_SIZE = 1024;
	private static final int PUT_RETIRED = -1;
	private static final int PUT_REPLACED = 0;
	private static final int PUT_INSERTED = 1;
	private static final VarHandle PAGE_ARRAY = MethodHandles.arrayElementVarHandle(Page[].class);
	private static final VarHandle LONG_ARRAY = MethodHandles.arrayElementVarHandle(long[].class);

	@FunctionalInterface
	public interface Visitor<T> {
		boolean visit(int index, T value);
	}

	private final int _pageSize;
	private final boolean _trackLive;
	private final Object _pagesLock = new Object();
	@SuppressWarnings("rawtypes")
	private volatile Page[] _pages = new Page[1];

	public PagedBlockTable() {
		this(DEFAULT_PAGE_SIZE, true);
	}

	public PagedBlockTable(boolean trackLive) {
		this(DEFAULT_PAGE_SIZE, trackLive);
	}

	public PagedBlockTable(int pageSize, boolean trackLive) {
		if(pageSize < 64 || Integer.bitCount(pageSize) != 1)
			throw new IllegalArgumentException("pageSize must be a power of two and at least 64: " + pageSize);
		_pageSize = pageSize;
		_trackLive = trackLive;
	}

	@SuppressWarnings("unchecked")
	public T get(int index) {
		checkIndex(index);
		int pageIdx = index / _pageSize;
		Page<?>[] pages = _pages;
		if(pageIdx >= pages.length)
			return null;
		Page<T> page = (Page<T>) PAGE_ARRAY.getAcquire(pages, pageIdx);
		return page == null ? null : page.get(index % _pageSize);
	}

	public boolean put(int index, T value) {
		checkIndex(index);
		if(value == null)
			return clear(index);
		int pageIdx = index / _pageSize;
		int offset = index % _pageSize;
		while(true) {
			Page<T> page = getOrCreatePage(pageIdx);
			int result = page.tryPut(offset, value);
			if(result != PUT_RETIRED)
				return result == PUT_INSERTED;
		}
	}

	@SuppressWarnings("unchecked")
	public boolean clear(int index) {
		checkIndex(index);
		int pageIdx = index / _pageSize;
		Page<?>[] pages = _pages;
		if(pageIdx >= pages.length)
			return false;
		Page<T> page = (Page<T>) PAGE_ARRAY.getAcquire(pages, pageIdx);
		if(page == null)
			return false;
		boolean removed = page.clear(index % _pageSize);
		if(page.tryRetireIfEmpty()) {
			synchronized(_pagesLock) {
				Page<?>[] current = _pages;
				if(pageIdx < current.length && PAGE_ARRAY.getAcquire(current, pageIdx) == page)
					PAGE_ARRAY.setRelease(current, pageIdx, null);
			}
		}
		return removed;
	}

	@SuppressWarnings("unchecked")
	public void setLive(int index) {
		if(!_trackLive)
			return;
		checkIndex(index);
		int pageIdx = index / _pageSize;
		Page<?>[] pages = _pages;
		if(pageIdx >= pages.length)
			return;
		Page<T> page = (Page<T>) PAGE_ARRAY.getAcquire(pages, pageIdx);
		if(page != null)
			page.setLive(index % _pageSize);
	}

	@SuppressWarnings("unchecked")
	public void clearLive(int index) {
		if(!_trackLive)
			return;
		checkIndex(index);
		int pageIdx = index / _pageSize;
		Page<?>[] pages = _pages;
		if(pageIdx >= pages.length)
			return;
		Page<T> page = (Page<T>) PAGE_ARRAY.getAcquire(pages, pageIdx);
		if(page != null)
			page.clearLive(index % _pageSize);
	}

	@SuppressWarnings("unchecked")
	public boolean forEachLive(Visitor<? super T> visitor, boolean reversed) {
		Page<?>[] pages = _pages;
		if(reversed) {
			for(int p = pages.length - 1; p >= 0; p--) {
				Page<T> page = (Page<T>) PAGE_ARRAY.getAcquire(pages, p);
				if(page != null && !page.forEachLive(visitor, true, p * _pageSize))
					return false;
			}
		}
		else {
			for(int p = 0; p < pages.length; p++) {
				Page<T> page = (Page<T>) PAGE_ARRAY.getAcquire(pages, p);
				if(page != null && !page.forEachLive(visitor, false, p * _pageSize))
					return false;
			}
		}
		return true;
	}

	@SuppressWarnings("unchecked")
	public void forEachVisible(Consumer<? super T> action) {
		Page<?>[] pages = _pages;
		for(int p = 0; p < pages.length; p++) {
			Page<T> page = (Page<T>) PAGE_ARRAY.getAcquire(pages, p);
			if(page != null)
				page.forEachVisible(action);
		}
	}

	@SuppressWarnings({"unchecked", "rawtypes"})
	private Page<T> getOrCreatePage(int pageIdx) {
		Page[] pages = _pages;
		if(pageIdx < pages.length) {
			Page<T> page = (Page<T>) PAGE_ARRAY.getAcquire(pages, pageIdx);
			if(page != null && !page.isRetired())
				return page;
		}
		synchronized(_pagesLock) {
			pages = _pages;
			if(pageIdx >= pages.length) {
				int newLen = pages.length;
				while(pageIdx >= newLen) {
					if(newLen > Integer.MAX_VALUE / 2)
						throw new IllegalStateException("PagedBlockTable capacity overflow");
					newLen *= 2;
				}
				pages = Arrays.copyOf(pages, newLen);
				_pages = pages;
			}
			Page<T> page = (Page<T>) PAGE_ARRAY.getAcquire(pages, pageIdx);
			if(page == null || page.isRetired()) {
				page = new Page<>(_pageSize, _trackLive);
				PAGE_ARRAY.setRelease(pages, pageIdx, page);
			}
			return page;
		}
	}

	private static void checkIndex(int index) {
		if(index < 0)
			throw new IndexOutOfBoundsException("Negative index: " + index);
	}

	private static final class Page<T> {
		private static final int RETIRED = Integer.MIN_VALUE;

		private final AtomicReferenceArray<T> _values;
		private final long[] _liveWords;
		private final AtomicInteger _count = new AtomicInteger();

		private Page(int size, boolean trackLive) {
			_values = new AtomicReferenceArray<>(size);
			_liveWords = trackLive ? new long[size / 64] : null;
		}

		private T get(int offset) {
			return _values.get(offset);
		}

		private int tryPut(int offset, T value) {
			while(true) {
				int count = _count.get();
				if(count == RETIRED)
					return PUT_RETIRED;
				if(_count.compareAndSet(count, count + 1))
					break;
			}
			boolean inserted = _values.getAndSet(offset, value) == null;
			if(!inserted)
				decrementCount();
			if(_liveWords != null)
				setLive(offset);
			return inserted ? PUT_INSERTED : PUT_REPLACED;
		}

		private boolean clear(int offset) {
			boolean removed = _values.getAndSet(offset, null) != null;
			if(removed)
				decrementCount();
			if(_liveWords != null)
				clearLive(offset);
			return removed;
		}

		private void decrementCount() {
			while(true) {
				int count = _count.get();
				if(count <= 0)
					return;
				if(_count.compareAndSet(count, count - 1))
					return;
			}
		}

		private boolean tryRetireIfEmpty() {
			return _count.compareAndSet(0, RETIRED);
		}

		private boolean isRetired() {
			return _count.get() == RETIRED;
		}

		private void setLive(int offset) {
			int word = offset / 64;
			long mask = 1L << (offset % 64);
			LONG_ARRAY.getAndBitwiseOrRelease(_liveWords, word, mask);
		}

		private void clearLive(int offset) {
			int word = offset / 64;
			long mask = 1L << (offset % 64);
			LONG_ARRAY.getAndBitwiseAndRelease(_liveWords, word, ~mask);
		}

		private boolean forEachLive(Visitor<? super T> visitor, boolean reversed, int baseOffset) {
			if(_liveWords == null)
				return forEachVisibleChecked(visitor, reversed, baseOffset);
			if(reversed) {
				for(int word = _liveWords.length - 1; word >= 0; word--) {
					long bits = (long) LONG_ARRAY.getAcquire(_liveWords, word);
					int wordBase = word * 64;
					while(bits != 0) {
						int bit = 63 - Long.numberOfLeadingZeros(bits);
						bits &= ~(1L << bit);
						int slot = wordBase + bit;
						T value = _values.get(slot);
						if(value != null && !visitor.visit(baseOffset + slot, value))
							return false;
					}
				}
			}
			else {
				for(int word = 0; word < _liveWords.length; word++) {
					long bits = (long) LONG_ARRAY.getAcquire(_liveWords, word);
					int wordBase = word * 64;
					while(bits != 0) {
						int bit = Long.numberOfTrailingZeros(bits);
						bits &= ~(1L << bit);
						int slot = wordBase + bit;
						T value = _values.get(slot);
						if(value != null && !visitor.visit(baseOffset + slot, value))
							return false;
					}
				}
			}
			return true;
		}

		private boolean forEachVisibleChecked(Visitor<? super T> visitor, boolean reversed, int baseOffset) {
			if(reversed) {
				for(int i = _values.length() - 1; i >= 0; i--) {
					T value = _values.get(i);
					if(value != null && !visitor.visit(baseOffset + i, value))
						return false;
				}
			}
			else {
				for(int i = 0; i < _values.length(); i++) {
					T value = _values.get(i);
					if(value != null && !visitor.visit(baseOffset + i, value))
						return false;
				}
			}
			return true;
		}

		private void forEachVisible(Consumer<? super T> action) {
			for(int i = 0; i < _values.length(); i++) {
				T value = _values.get(i);
				if(value != null)
					action.accept(value);
			}
		}
	}
}
