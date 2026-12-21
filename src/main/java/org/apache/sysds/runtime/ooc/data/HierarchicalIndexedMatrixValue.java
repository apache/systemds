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
import java.util.function.Consumer;

import org.apache.sysds.runtime.instructions.spark.data.IndexedMatrixValue;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.runtime.matrix.data.MatrixIndexes;
import org.apache.sysds.runtime.matrix.data.MatrixValue;
import org.apache.sysds.runtime.ooc.cache.io.SpillableObjectRegistry;
import org.apache.sysds.runtime.ooc.util.OOCBlockGrid;
import org.apache.sysds.utils.MemoryEstimates;

/**
 * Atomic sector tile spanning {@code 2^level} base blocks per axis, with {@code (sectorCoord, level)} packed into
 * {@link MatrixIndexes}. Holds either a single leaf {@link MatrixBlock} or a tree of child sectors/tiles (depth 1 for
 * zero-copy uniform sectors; deeper when an adaptive sector merges only some quadrants).
 */
public final class HierarchicalIndexedMatrixValue extends IndexedMatrixValue {
	private static final long serialVersionUID = 1L;
	public static final long LEAF_OVERHEAD = 32;
	private static final long PACK_HEADER_BYTES = 96;
	private static final long EMPTY_LEAF_BYTES = new HierarchicalIndexedMatrixValue(0, 0, 0,
		new MatrixBlock(1, 1, true)).size();

	private HierarchicalIndexedMatrixValue[] _children;
	private int _rows, _cols, _leafCount = 1;
	private long _bytes;

	public HierarchicalIndexedMatrixValue() {
	}

	public HierarchicalIndexedMatrixValue(long row, long col, int level, MatrixBlock block) {
		super(new MatrixIndexes(encode(row, level), encode(col, level)), block);
		_rows = block.getNumRows();
		_cols = block.getNumColumns();
		_bytes = super.size() + LEAF_OVERHEAD;
	}

	public HierarchicalIndexedMatrixValue(long row, long col, int level, int rows, int cols,
		HierarchicalIndexedMatrixValue[] children) {

		super(new MatrixIndexes(encode(row, level), encode(col, level)), null);
		_rows = rows;
		_cols = cols;
		_children = children;
		_bytes = packHeaderBytes(children.length);
		int leaves = 0;
		for(HierarchicalIndexedMatrixValue child : children) {
			_bytes += child.size();
			leaves += child.tileCount();
		}
		_leafCount = leaves;
	}

	public static long packHeaderBytes(long childCount) {
		return PACK_HEADER_BYTES + (long) MemoryEstimates.objectArrayCost(childCount);
	}

	/**
	 * Upper bound on exact-sector overhead beyond its stored tiles: header, child array, and empty placeholder leaves.
	 */
	public static long sectorOverhead(long tiles) {
		return packHeaderBytes(tiles) + tiles * EMPTY_LEAF_BYTES;
	}

	/** Packs a 0-based 1D sector coordinate and {@code level} into a positive {@link MatrixIndexes} entry. */
	public static long encode(long coordinate, int level) {
		return (2 * coordinate + 1) * (1L << level);
	}

	/** Extracts {@code level} (trailing zero count) from an encoded {@link MatrixIndexes} entry. */
	public static int level(long code) {
		return Long.numberOfTrailingZeros(code);
	}

	/** Converts a power-of-2 sector width in base tiles ({@code span = 2^level}) to its {@code level}. */
	public static int levelForSpan(int span) {
		return Integer.numberOfTrailingZeros(span);
	}

	/** Decodes the 0-based 1D sector coordinate from an encoded {@link MatrixIndexes} entry. */
	public static long decodeCoord(long code, int level) {
		return ((code >>> level) - 1) >>> 1;
	}

	public static long decodeCoord(long code) {
		return decodeCoord(code, level(code));
	}

	/** Decodes the 0-based starting base-tile coordinate ({@code sectorCoord * 2^level}) covered by {@code code}. */
	public static long start(long code) {
		int lvl = level(code);
		return decodeCoord(code, lvl) << lvl;
	}

	public int level() {
		return level(getIndexes().getRowIndex());
	}

	/** Width of this sector per axis in base tiles ({@code 2^level}). */
	public int span() {
		return 1 << level();
	}

	/** 0-based sector row index at this {@link #level()}. */
	public long sectorRow() {
		return decodeCoord(getIndexes().getRowIndex(), level());
	}

	/** 0-based sector column index at this {@link #level()}. */
	public long sectorCol() {
		return decodeCoord(getIndexes().getColumnIndex(), level());
	}

	/** 0-based starting base-tile row covered by this sector ({@code sectorRow() * span()}). */
	public long firstRow() {
		return start(getIndexes().getRowIndex());
	}

	/** 0-based starting base-tile column covered by this sector ({@code sectorCol() * span()}). */
	public long firstCol() {
		return start(getIndexes().getColumnIndex());
	}

	public int rows() {
		return _rows;
	}

	public int cols() {
		return _cols;
	}

	public int rowTiles(int blocksize) {
		return OOCBlockGrid.ceilDivInt(_rows, blocksize);
	}

	public int colTiles(int blocksize) {
		return OOCBlockGrid.ceilDivInt(_cols, blocksize);
	}

	public boolean isPacked() {
		return _children != null;
	}

	public int count() {
		return _children.length;
	}

	public HierarchicalIndexedMatrixValue child(int index) {
		return _children[index];
	}

	@Override
	public boolean isTileContainer() {
		return true;
	}

	@Override
	public int tileCount() {
		return _leafCount;
	}

	@Override
	public IndexedMatrixValue tileAt(int index) {
		if(index < 0 || index >= _leafCount)
			throw new IndexOutOfBoundsException("Tile index out of range: " + index);
		if(!isPacked())
			return new IndexedMatrixValue(OOCBlockGrid.indexes(firstRow(), firstCol()), getValue());
		if(_leafCount == _children.length) {
			HierarchicalIndexedMatrixValue child = _children[index];
			if(!child.isPacked())
				return new IndexedMatrixValue(OOCBlockGrid.indexes(child.firstRow(), child.firstCol()), child.getValue());
			return child.tileAt(0);
		}
		int offset = index;
		for(HierarchicalIndexedMatrixValue child : _children) {
			int count = child.tileCount();
			if(offset < count)
				return child.tileAt(offset);
			offset -= count;
		}
		throw new IndexOutOfBoundsException("Tile index out of range: " + index);
	}

	@Override
	public void forEachTile(Consumer<IndexedMatrixValue> consumer) {
		if(isPacked()) {
			for(HierarchicalIndexedMatrixValue child : _children)
				child.forEachTile(consumer);
		}
		else
			consumer.accept(new IndexedMatrixValue(OOCBlockGrid.indexes(firstRow(), firstCol()), getValue()));
	}

	@Override
	public int logicalBlockCount(int blocksize) {
		return blocksize > 0 ? OOCBlockGrid.tileCount(_rows, _cols, blocksize) : _leafCount;
	}

	@Override
	public IndexedMatrixValue copyValue() {
		return copy();
	}

	@Override
	public MatrixValue getValue() {
		if(isPacked())
			throw new UnsupportedOperationException("A hierarchical pack has multiple matrix blocks.");
		return super.getValue();
	}

	@Override
	public long size() {
		return _bytes;
	}

	public HierarchicalIndexedMatrixValue copy() {
		if(isPacked()) {
			HierarchicalIndexedMatrixValue[] children = new HierarchicalIndexedMatrixValue[count()];
			for(int i = 0; i < count(); i++)
				children[i] = child(i).copy();
			return new HierarchicalIndexedMatrixValue(sectorRow(), sectorCol(), level(), _rows, _cols, children);
		}
		return new HierarchicalIndexedMatrixValue(sectorRow(), sectorCol(), level(),
			SpillableObjectRegistry.copyMatrixBlock((MatrixBlock) getValue()));
	}

	@Override
	public void write(DataOutput out) throws IOException {
		getIndexes().write(out);
		out.writeInt(_rows);
		out.writeInt(_cols);
		out.writeInt(isPacked() ? count() : -1);
		if(isPacked()) {
			for(HierarchicalIndexedMatrixValue child : _children)
				child.write(out);
			return;
		}
		SpillableObjectRegistry.writeMatrixBlock(out, (MatrixBlock) getValue());
	}

	@Override
	public void read(DataInput in) throws IOException {
		getIndexes().readFields(in);
		_rows = in.readInt();
		_cols = in.readInt();
		int count = in.readInt();
		if(count >= 0) {
			_children = new HierarchicalIndexedMatrixValue[count];
			_bytes = packHeaderBytes(count);
			int leaves = 0;
			for(int i = 0; i < count; i++) {
				_children[i] = new HierarchicalIndexedMatrixValue();
				_children[i].read(in);
				_bytes += _children[i].size();
				leaves += _children[i].tileCount();
			}
			_leafCount = leaves;
		}
		else {
			super.setValue(SpillableObjectRegistry.readMatrixBlock(in));
			_bytes = super.size() + LEAF_OVERHEAD;
			_leafCount = 1;
		}
	}
}
