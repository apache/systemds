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

package org.apache.sysds.runtime.ooc.data;

import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.util.Iterator;
import java.util.List;
import java.util.NoSuchElementException;
import java.util.function.Consumer;

import org.apache.sysds.runtime.instructions.spark.data.IndexedMatrixValue;
import org.apache.sysds.runtime.matrix.data.MatrixValue;
import org.apache.sysds.runtime.matrix.data.MatrixIndexes;
import org.apache.sysds.runtime.ooc.cache.io.SpillableObjectRegistry;
import org.apache.sysds.utils.MemoryEstimates;

public final class PackedIndexedMatrixValue extends IndexedMatrixValue implements Iterable<IndexedMatrixValue> {
	private static final long serialVersionUID = 1L;
	private IndexedMatrixValue[] _tiles;
	private long[] _sizes;
	private long _bytes;

	public PackedIndexedMatrixValue() {
	}

	public PackedIndexedMatrixValue(List<IndexedMatrixValue> tiles, long[] sizes) {
		this(tiles.toArray(new IndexedMatrixValue[0]), sizes.clone());
	}

	private PackedIndexedMatrixValue(IndexedMatrixValue[] tiles, long[] sizes) {
		super(new MatrixIndexes(tiles[0].getIndexes()), null);
		if(tiles.length != sizes.length)
			throw new IllegalArgumentException("Packed tiles and sizes must have the same length.");
		_tiles = tiles;
		_sizes = sizes;
		_bytes = memoryOverhead(tiles.length);
		for(long size : sizes)
			_bytes += size;
	}

	public static PackedIndexedMatrixValue fromOwnedArrays(IndexedMatrixValue[] tiles, long[] sizes) {
		return new PackedIndexedMatrixValue(tiles, sizes);
	}

	/** Wrapper and array overhead for a pack of {@code count} tiles (-8 each removes the ref already counted in 112). */
	public static long memoryOverhead(int count) {
		return 112 + (long) MemoryEstimates.objectArrayCost(count) - 8 +
			(long) MemoryEstimates.longArrayCost(count) - 8;
	}

	public int count() {
		return _tiles.length;
	}

	public IndexedMatrixValue tile(int position) {
		return _tiles[position];
	}

	public long tileBytes(int position) {
		return _sizes[position];
	}

	@Override
	public boolean isTileContainer() {
		return true;
	}

	@Override
	public int tileCount() {
		return _tiles.length;
	}

	@Override
	public IndexedMatrixValue tileAt(int index) {
		return _tiles[index];
	}

	@Override
	public void forEachTile(Consumer<IndexedMatrixValue> consumer) {
		for(IndexedMatrixValue tile : _tiles)
			tile.forEachTile(consumer);
	}

	@Override
	public int logicalBlockCount(int blocksize) {
		return _tiles.length;
	}

	@Override
	public IndexedMatrixValue copyValue() {
		IndexedMatrixValue[] tiles = new IndexedMatrixValue[_tiles.length];
		for(int i = 0; i < _tiles.length; i++)
			tiles[i] = _tiles[i].copyValue();
		return new PackedIndexedMatrixValue(tiles, _sizes.clone());
	}

	@Override
	public Iterator<IndexedMatrixValue> iterator() {
		return new Iterator<>() {
			private int _position;

			@Override
			public boolean hasNext() {
				return _position < count();
			}

			@Override
			public IndexedMatrixValue next() {
				if(!hasNext()) throw new NoSuchElementException();
				return tile(_position++);
			}
		};
	}

	@Override
	public MatrixValue getValue() {
		throw new UnsupportedOperationException("A packed value contains unchanged indexed tiles.");
	}

	@Override
	public void setValue(MatrixValue value) {
		throw new UnsupportedOperationException("A packed value contains unchanged indexed tiles.");
	}

	@Override
	public void set(MatrixIndexes indexes, MatrixValue value) {
		throw new UnsupportedOperationException("A packed value contains unchanged indexed tiles.");
	}

	@Override
	public long size() {
		return _bytes;
	}

	@Override
	public void write(DataOutput out) throws IOException {
		out.writeInt(count());
		for(int i = 0; i < count(); i++) {
			out.writeLong(_sizes[i]);
			SpillableObjectRegistry.write(out, _tiles[i]);
		}
	}

	@Override
	public void read(DataInput in) throws IOException {
		int count = in.readInt();
		_tiles = new IndexedMatrixValue[count];
		_sizes = new long[count];
		_bytes = memoryOverhead(count);
		for(int i = 0; i < count; i++) {
			_sizes[i] = in.readLong();
			_tiles[i] = (IndexedMatrixValue) SpillableObjectRegistry.read(in);
			_bytes += _sizes[i];
		}
		super.set(new MatrixIndexes(tile(0).getIndexes()), null);
	}
}
