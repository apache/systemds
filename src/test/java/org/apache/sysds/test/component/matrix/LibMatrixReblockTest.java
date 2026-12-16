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

package org.apache.sysds.test.component.matrix;

import org.apache.sysds.runtime.compress.CompressedMatrixBlock;
import org.apache.sysds.runtime.compress.CompressedMatrixBlockFactory;
import org.apache.sysds.runtime.data.SparseBlockCOO;
import org.apache.sysds.runtime.data.SparseBlockCSR;
import org.apache.sysds.runtime.matrix.data.LibMatrixReblock;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.test.TestUtils;
import org.junit.Assert;
import org.junit.Test;

public class LibMatrixReblockTest {
	@Test
	public void testSparseAssemblesCSR() {
		Assert.assertTrue(check(0.05, 1, false).getSparseBlock() instanceof SparseBlockCSR);
	}

	@Test
	public void testVerySparseAssemblesCOO() {
		Assert.assertTrue(check(0.0005, 2, false).getSparseBlock() instanceof SparseBlockCOO);
	}

	@Test
	public void testDense() {
		Assert.assertFalse(check(0.9, 3, false).isInSparseFormat());
	}

	@Test
	public void testEmptyAndCompressedParts() {
		check(0.05, 4, true);
	}

	private static MatrixBlock check(double sparsity, long seed, boolean special) {
		int blen = 40, rows = 230, cols = 170;
		int rowBlocks = (rows + blen - 1) / blen, colBlocks = (cols + blen - 1) / blen;
		MatrixBlock[] parts = new MatrixBlock[rowBlocks * colBlocks];
		int[] rowOffsets = new int[parts.length], colOffsets = new int[parts.length];
		MatrixBlock expected = new MatrixBlock(rows, cols, false);
		expected.allocateDenseBlock();
		// parts are given in reverse order, which assembling must not depend on
		for(int i = parts.length - 1, p = 0; i >= 0; i--, p++) {
			int r = i / colBlocks * blen, c = i % colBlocks * blen;
			int height = Math.min(blen, rows - r), width = Math.min(blen, cols - c);
			MatrixBlock part = TestUtils.generateTestMatrixBlock(height, width, -1, 1, sparsity, seed * 1000 + i);
			if(special && i % 5 == 0)
				part = new MatrixBlock(height, width, true);
			expected.copy(r, r + height - 1, c, c + width - 1, part, false);
			if(special && i % 5 == 1) {
				MatrixBlock dense = TestUtils.generateTestMatrixBlock(height, width, 1, 3, 1.0, seed * 1000 + i);
				expected.copy(r, r + height - 1, c, c + width - 1, dense, false);
				part = CompressedMatrixBlockFactory.compress(dense).getLeft();
				Assert.assertTrue(part instanceof CompressedMatrixBlock || part.getNonZeros() > 0);
			}
			parts[p] = part;
			rowOffsets[p] = r;
			colOffsets[p] = c;
		}
		expected.recomputeNonZeros();
		MatrixBlock result = LibMatrixReblock.reblock(parts, rowOffsets, colOffsets, rows, cols);
		Assert.assertEquals(expected.getNonZeros(), result.getNonZeros());
		TestUtils.compareMatrices(expected, result, 0);
		return result;
	}
}
