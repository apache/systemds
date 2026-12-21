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

package org.apache.sysds.runtime.ooc.util;

import java.util.Iterator;

import org.apache.sysds.runtime.matrix.data.MatrixIndexes;
import org.apache.sysds.runtime.meta.DataCharacteristics;
import org.apache.sysds.runtime.ooc.planning.OOCAccessPattern;
import org.apache.sysds.runtime.ooc.planning.OOCStoreLayout;

public record OOCBlockGrid(long rows, long cols, int blocksize) {
	@FunctionalInterface
	public interface OverlapConsumer {
		void accept(MatrixIndexes outputIndex, int srcRow, int srcCol, int rows, int cols, int dstRow, int dstCol);
	}

	public OOCBlockGrid {
		if(rows < 0 || cols < 0 || blocksize <= 0)
			throw new IllegalArgumentException(
				"Invalid block grid: " + rows + "x" + cols + " (blocksize " + blocksize + ")");
	}

	public static OOCBlockGrid of(DataCharacteristics dc) {
		if(!OOCDimensions.known(dc))
			throw new IllegalArgumentException("Block grid requires known dimensions and positive block size.");
		return new OOCBlockGrid(dc.getRows(), dc.getCols(), dc.getBlocksize());
	}

	private static OOCBlockGrid ofNullable(DataCharacteristics dc) {
		if(!OOCDimensions.known(dc))
			return null;
		return new OOCBlockGrid(dc.getRows(), dc.getCols(), dc.getBlocksize());
	}

	public static long ceilDiv(long value, long divisor) {
		return value <= 0 ? 0 : (value - 1) / divisor + 1;
	}

	public static int ceilDivInt(long value, long divisor) {
		return Math.toIntExact(ceilDiv(value, divisor));
	}

	/** Returns the actual extent of 0-based block {@code blockIndex0} ({@code blocksize}, or edge remainder). */
	public static int blockExtent(long total, long blockIndex0, int blocksize) {
		return (int) Math.min(blocksize, total - blockIndex0 * blocksize);
	}

	public static int tileCount(int rows, int cols, int blocksize) {
		return Math.toIntExact(ceilDiv(rows, blocksize) * ceilDiv(cols, blocksize));
	}

	public static long numBlocks(DataCharacteristics dc) {
		OOCBlockGrid grid = ofNullable(dc);
		return grid == null ? -1 : grid.numBlocks();
	}

	public static long numRowBlocks(DataCharacteristics dc) {
		OOCBlockGrid grid = ofNullable(dc);
		return grid == null ? -1 : grid.numRowBlocks();
	}

	public static long numColBlocks(DataCharacteristics dc) {
		OOCBlockGrid grid = ofNullable(dc);
		return grid == null ? -1 : grid.numColBlocks();
	}

	/** Converts 0-based block coordinates into 1-based {@link MatrixIndexes}. */
	public static MatrixIndexes indexes(long rowBlock0, long colBlock0) {
		return new MatrixIndexes(rowBlock0 + 1, colBlock0 + 1);
	}

	/** Lazily enumerates all 1-based {@link MatrixIndexes} in {@code COL_MAJOR} order if requested, otherwise {@code ROW_MAJOR}. */
	public static Iterable<MatrixIndexes> accessOrder(DataCharacteristics dc, OOCAccessPattern pattern) {
		long rows = dc.getRows() == 0 ? 0 : dc.getNumRowBlocks();
		long cols = dc.getCols() == 0 ? 0 : dc.getNumColBlocks();
		return () -> new Iterator<>() {
			private final long _size = rows * cols;
			private long _position;

			@Override
			public boolean hasNext() {
				return _position < _size;
			}

			@Override
			public MatrixIndexes next() {
				long position = _position++;
				return pattern == OOCAccessPattern.COL_MAJOR ? new MatrixIndexes(position % rows + 1,
					position / rows + 1) : new MatrixIndexes(position / cols + 1, position % cols + 1);
			}
		};
	}

	/**
	 * Splits an input tile at 0-based cell origin {@code (inputRowStart, inputColStart)} across an output grid of
	 * {@code outputBlocksize} anchored at {@code (0, 0)}.
	 */
	public static void forEachOverlap(long inputRowStart, long inputColStart, int inputRows, int inputCols,
		int outputBlocksize, OverlapConsumer consumer) {

		forEachOverlap(inputRowStart, inputColStart, inputRows, inputCols, inputRowStart, inputRowStart + inputRows,
			inputColStart, inputColStart + inputCols, 0, 0, outputBlocksize, consumer);
	}

	/**
	 * Clips the input tile against the half-open 0-based cell window
	 * {@code [windowRowStart, windowRowEnd) x [windowColStart, windowColEnd)}, splits the overlap onto an output grid
	 * anchored at {@code (outputOriginRow, outputOriginCol)}, and reports 1-based output {@link MatrixIndexes} with
	 * tile-local {@code (srcRow, srcCol)}, extent {@code (rows, cols)}, and destination offsets
	 * {@code (dstRow, dstCol)}.
	 */
	public static void forEachOverlap(long inputRowStart, long inputColStart, int inputRows, int inputCols,
		long windowRowStart, long windowRowEnd, long windowColStart, long windowColEnd, long outputOriginRow,
		long outputOriginCol, int outputBlocksize, OverlapConsumer consumer) {

		long rowStart = Math.max(windowRowStart, inputRowStart);
		long colStart = Math.max(windowColStart, inputColStart);
		long rowEnd = Math.min(windowRowEnd, inputRowStart + inputRows);
		long colEnd = Math.min(windowColEnd, inputColStart + inputCols);
		if(rowStart >= rowEnd || colStart >= colEnd)
			return;

		long outputRowStart = (rowStart - outputOriginRow) / outputBlocksize;
		long outputRowEnd = (rowEnd - outputOriginRow - 1) / outputBlocksize;
		long outputColStart = (colStart - outputOriginCol) / outputBlocksize;
		long outputColEnd = (colEnd - outputOriginCol - 1) / outputBlocksize;
		for(long outputRow = outputRowStart; outputRow <= outputRowEnd; outputRow++) {
			long targetRowStart = outputOriginRow + outputRow * outputBlocksize;
			long copyRowStart = Math.max(rowStart, targetRowStart);
			int copyRows = (int) (Math.min(rowEnd, targetRowStart + outputBlocksize) - copyRowStart);
			int srcRow = (int) (copyRowStart - inputRowStart);
			int dstRow = (int) (copyRowStart - targetRowStart);
			for(long outputCol = outputColStart; outputCol <= outputColEnd; outputCol++) {
				long targetColStart = outputOriginCol + outputCol * outputBlocksize;
				long copyColStart = Math.max(colStart, targetColStart);
				int copyCols = (int) (Math.min(colEnd, targetColStart + outputBlocksize) - copyColStart);
				consumer.accept(indexes(outputRow, outputCol), srcRow, (int) (copyColStart - inputColStart), copyRows,
					copyCols, dstRow, (int) (copyColStart - targetColStart));
			}
		}
	}

	public long numRowBlocks() {
		return rows == 0 || cols == 0 ? 0 : ceilDiv(rows, blocksize);
	}

	public long numColBlocks() {
		return rows == 0 || cols == 0 ? 0 : ceilDiv(cols, blocksize);
	}

	public long numBlocks() {
		return Math.multiplyExact(numRowBlocks(), numColBlocks());
	}

	public int slot(OOCStoreLayout layout, MatrixIndexes indexes) {
		return slot(layout, indexes.getRowIndex(), indexes.getColumnIndex());
	}

	/** Maps 1-based block coordinates to a 0-based linear slot index in {@code layout}. */
	public int slot(OOCStoreLayout layout, long row1, long col1) {
		long index = layout == OOCStoreLayout.ROW_MAJOR ? (row1 - 1) * numColBlocks() + col1 - 1 :
			(col1 - 1) * numRowBlocks() + row1 - 1;
		return Math.toIntExact(index);
	}

	/** Inverse of {@link #slot(OOCStoreLayout, long, long)}: maps a 0-based slot back to 1-based {@link MatrixIndexes}. */
	public MatrixIndexes indexes(OOCStoreLayout layout, int slot) {
		long width = layout == OOCStoreLayout.ROW_MAJOR ? numColBlocks() : numRowBlocks();
		long outer = slot / width + 1L;
		long inner = slot % width + 1L;
		return layout == OOCStoreLayout.ROW_MAJOR ? new MatrixIndexes(outer, inner) : new MatrixIndexes(inner, outer);
	}
}
