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

package org.apache.sysds.test.component.matrix.libMatrixReorg;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.Collection;

import org.apache.sysds.runtime.matrix.data.LibMatrixReorg;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.test.TestUtils;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.Parameterized;
import org.junit.runners.Parameterized.Parameters;

@RunWith(value = Parameterized.class)
public class TransposeDenseSparseTest {
	private static final double FEW_NON_ZEROS = 0.01;
	private static final double MANY_NON_ZEROS = 0.3;

	@Parameterized.Parameter
	public int rows;
	@Parameterized.Parameter(1)
	public int cols;
	@Parameterized.Parameter(2)
	public double sparsity;
	@Parameterized.Parameter(3)
	public int threads;

	@Parameters(name = "{0}x{1}, sparsity={2}, threads={3}")
	public static Collection<Object[]> data() {
		ArrayList<Object[]> tests = new ArrayList<>();
		for(double sparsity : new double[] {FEW_NON_ZEROS, MANY_NON_ZEROS}) {
			for(int threads : new int[] {1, 4}) {
				tests.add(new Object[] {4000, 300, sparsity, threads}); // tall
				tests.add(new Object[] {1100, 1100, sparsity, threads}); // square
				tests.add(new Object[] {300, 4000, sparsity, threads}); // wide
			}
		}
		return tests;
	}

	@Test
	public void testTransposeDenseToSparse() {
		// smaller inputs ignore the thread count
		assertTrue(rows * cols >= LibMatrixReorg.PAR_NUMCELL_THRESHOLD);

		MatrixBlock in = createDenseInput();
		MatrixBlock out = LibMatrixReorg.transpose(in, new MatrixBlock(cols, rows, true), threads);

		assertTrue(out.isInSparseFormat());
		assertTransposed(in, out);
	}

	private MatrixBlock createDenseInput() {
		MatrixBlock in = TestUtils.generateTestMatrixBlock(rows, cols, -10, 10, sparsity, 42);
		in.sparseToDense();
		assertFalse(in.isInSparseFormat());
		return in;
	}

	private void assertTransposed(MatrixBlock in, MatrixBlock out) {
		assertEquals(cols, out.getNumRows());
		assertEquals(rows, out.getNumColumns());
		// recount, as transpose copies nnz from the input
		assertEquals(in.getNonZeros(), out.recomputeNonZeros());

		for(int i = 0; i < rows; i++)
			for(int j = 0; j < cols; j++)
				assertEquals(in.get(i, j), out.get(j, i), 0.0);
	}
}
