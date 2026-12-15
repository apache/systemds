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

package org.apache.sysds.runtime.matrix.data;

import java.util.Arrays;
import java.util.Comparator;
import java.util.stream.IntStream;

import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.compress.CompressedMatrixBlock;
import org.apache.sysds.runtime.data.SparseBlock;
import org.apache.sysds.runtime.data.SparseBlockCOO;
import org.apache.sysds.runtime.data.SparseBlockCSR;
import org.apache.sysds.runtime.data.SparseBlockFactory;
import org.apache.sysds.utils.MemoryEstimates;

/**
 * Changes the blocking of matrices.
 */
public class LibMatrixReblock {
	private LibMatrixReblock() {
	}

	/**
	 * Reblocks non-overlapping parts, such as the tiles of a grid, into one block of the given size. Cells no part
	 * covers are zero.
	 *
	 * @param parts      the parts
	 * @param rowOffsets first row of each part in the result
	 * @param colOffsets first column of each part in the result
	 * @param rows       rows of the result
	 * @param cols       columns of the result
	 * @return the reblocked larger block
	 */
	public static MatrixBlock reblock(MatrixBlock[] parts, int[] rowOffsets, int[] colOffsets, int rows, int cols) {
		MatrixBlock[] in = new MatrixBlock[parts.length];
		long nnz = 0;
		for(int i = 0; i < parts.length; i++) {
			in[i] = parts[i] instanceof CompressedMatrixBlock ?
				CompressedMatrixBlock.getUncompressed(parts[i], "Assemble") : parts[i];
			if(rowOffsets[i] + in[i].rlen > rows || colOffsets[i] + in[i].clen > cols)
				throw new DMLRuntimeException("Part " + i + " exceeds the assembled " + rows + " x " + cols + " block.");
			nnz += in[i].getNonZeros();
		}
		if(MatrixBlock.evalSparseFormatInMemory(rows, cols, nnz))
			return new MatrixBlock(rows, cols, nnz,
				assembleSparse(in, rowOffsets, colOffsets, rows, Math.toIntExact(nnz),
					sparseType(rows, cols, nnz) == SparseBlock.Type.COO));
		MatrixBlock result = new MatrixBlock(rows, cols, false);
		result.allocateDenseBlock();
		for(int i = 0; i < in.length; i++)
			result.copy(rowOffsets[i], rowOffsets[i] + in[i].rlen - 1, colOffsets[i], colOffsets[i] + in[i].clen - 1,
				in[i], false);
		result.setNonZeros(nnz);
		return result;
	}

	/**
	 * Returns the in-memory bytes of a block that {@link #reblock} creates with the given non-zeros.
	 */
	public static long reblockedSize(int rows, int cols, long nnz) {
		if(!MatrixBlock.evalSparseFormatInMemory(rows, cols, nnz))
			return MatrixBlock.estimateSizeInMemory(rows, cols, nnz);
		return MatrixBlock.estimateSizeSparseInMemory(rows, cols, (double) nnz / rows / cols,
			sparseType(rows, cols, nnz));
	}

	/**
	 * Returns the temporary bytes that {@link #reblock} needs besides its result.
	 */
	public static long reblockWorkspace(int rows, int cols, long nnz) {
		return MatrixBlock.evalSparseFormatInMemory(rows, cols, nnz) ? (long) MemoryEstimates.intArrayCost(rows + 1) : 0;
	}

	/**
	 * Returns the format of a sparse result: COO or CSR, whichever is smaller, as for ultra-sparse blocks read from disk.
	 */
	private static SparseBlock.Type sparseType(int rows, int cols, long nnz) {
		double sparsity = (double) nnz / rows / cols;
		return SparseBlockFactory.estimateSizeSparseInMemory(SparseBlock.Type.COO, rows, cols, sparsity) <
			SparseBlockFactory.estimateSizeSparseInMemory(SparseBlock.Type.CSR, rows, cols, sparsity) ?
			SparseBlock.Type.COO : SparseBlock.Type.CSR;
	}

	/**
	 * Counts the non-zeros per row of the result, then copies each part's rows to their offsets.
	 */
	private static SparseBlock assembleSparse(MatrixBlock[] parts, int[] rowOffsets, int[] colOffsets, int rows,
		int nnz, boolean coo) {
		int[] order = IntStream.range(0, parts.length).boxed()
			.sorted(Comparator.<Integer> comparingInt(i -> colOffsets[i]).thenComparingInt(i -> rowOffsets[i]))
			.mapToInt(Integer::intValue).toArray();
		int[] offsets = new int[rows + 1];
		for(int i : order) {
			MatrixBlock block = parts[i];
			int row = rowOffsets[i];
			if(block.isEmptyBlock(false))
				continue;
			if(block.isInSparseFormat()) {
				SparseBlock sparse = block.getSparseBlock();
				if(sparse instanceof SparseBlockCOO coordinates) {
					int[] indexes = coordinates.rowIndexes();
					for(int k = 0; k < coordinates.size(); k++)
						offsets[row + indexes[k] + 1]++;
				}
				else
					for(int r = 0; r < block.getNumRows(); r++)
						offsets[row + r + 1] += sparse.size(r);
			}
			else {
				for(int r = 0; r < block.getNumRows(); r++)
					for(int c = 0; c < block.getNumColumns(); c++)
						if(block.get(r, c) != 0)
							offsets[row + r + 1]++;
			}
		}
		for(int r = 0; r < rows; r++)
			offsets[r + 1] += offsets[r];
		SparseBlockCOO out = coo ? new SparseBlockCOO(rows, Math.max(1, nnz), nnz) : null;
		int[] columns = coo ? out.indexes() : new int[nnz];
		double[] values = coo ? out.values() : new double[nnz];
		if(coo)
			for(int r = 0; r < rows; r++)
				Arrays.fill(out.rowIndexes(), offsets[r], offsets[r + 1], r);
		for(int i : order) {
			MatrixBlock block = parts[i];
			int row = rowOffsets[i], col = colOffsets[i];
			if(block.isEmptyBlock(false))
				continue;
			if(block.isInSparseFormat()) {
				SparseBlock sparse = block.getSparseBlock();
				if(sparse instanceof SparseBlockCOO coordinates) {
					int[] indexes = coordinates.rowIndexes();
					for(int begin = 0, end; begin < coordinates.size(); begin = end) {
						int r = indexes[begin];
						end = begin + 1;
						while(end < coordinates.size() && indexes[end] == r)
							end++;
						copyRow(coordinates.indexes(), coordinates.values(), begin, end - begin, col, columns, values,
							offsets[row + r]);
						offsets[row + r] += end - begin;
					}
				}
				else {
					for(int r = 0; r < block.getNumRows(); r++) {
						int count = sparse.size(r);
						if(count == 0)
							continue;
						copyRow(sparse.indexes(r), sparse.values(r), sparse.pos(r), count, col, columns, values,
							offsets[row + r]);
						offsets[row + r] += count;
					}
				}
			}
			else {
				for(int r = 0; r < block.getNumRows(); r++)
					for(int c = 0; c < block.getNumColumns(); c++) {
						double value = block.get(r, c);
						if(value != 0) {
							int position = offsets[row + r]++;
							columns[position] = col + c;
							values[position] = value;
						}
					}
			}
		}
		if(coo)
			return out;
		for(int r = rows; r > 0; r--)
			offsets[r] = offsets[r - 1];
		offsets[0] = 0;
		return new SparseBlockCSR(offsets, columns, values, nnz);
	}

	private static void copyRow(int[] indexes, double[] source, int start, int count, int columnOffset, int[] columns,
		double[] values, int position) {
		System.arraycopy(source, start, values, position, count);
		if(columnOffset == 0)
			System.arraycopy(indexes, start, columns, position, count);
		else
			for(int i = 0; i < count; i++)
				columns[position + i] = columnOffset + indexes[start + i];
	}
}
