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

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import org.apache.sysds.common.Opcodes;
import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.data.DenseBlock;
import org.apache.sysds.runtime.data.DenseBlockLDRB;
import org.apache.sysds.runtime.data.DenseBlockLFP64;
import org.apache.sysds.runtime.instructions.InstructionUtils;
import org.apache.sysds.runtime.matrix.data.LibMatrixAgg;
import org.apache.sysds.runtime.matrix.data.LibMatrixMult;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.runtime.matrix.operators.AggregateUnaryOperator;
import org.apache.sysds.test.TestUtils;
import org.junit.BeforeClass;
import org.junit.Test;

public class DenseBlockLDRBAggMultTest {
	private static final int PAR_THREADS = 4;
	private static final int AGG_ROWS = 1001;
	private static final int AGG_COLS = 300;
	private static final int AGG_ROWS_PER_BLOCK = 37; // 1001 % 37 = 2; task boundaries land mid-block (lpos > 0, bil < biu)

	private static MatrixBlock _aggRef;
	private static MatrixBlock _aggLdrb;

	@BeforeClass
	public static void setUpClass() {
		_aggRef = MatrixBlock.randOperations(AGG_ROWS, AGG_COLS, 1.0, -5.0, 5.0, "uniform", 7);
		_aggLdrb = toMultiBlockLDRB(_aggRef, AGG_ROWS_PER_BLOCK);
	}

	@Test
	public void testMultiBlockKahanSum() {
		assertMultiBlockAgg(Opcodes.UAKP.toString());
	}

	@Test
	public void testMultiBlockSum() {
		assertMultiBlockAgg(Opcodes.UAP.toString());
	}

	@Test
	public void testMultiBlockSumSq() {
		assertMultiBlockAgg(Opcodes.UASQKP.toString());
	}

	@Test
	public void testMultiBlockMin() {
		assertMultiBlockAgg(Opcodes.UAMIN.toString());
	}

	@Test
	public void testMultiBlockMax() {
		assertMultiBlockAgg(Opcodes.UAMAX.toString());
	}

	@Test
	public void testMultiBlockMean() {
		assertMultiBlockAgg(Opcodes.UAMEAN.toString());
	}

	@Test
	public void testMultiBlockVar() {
		assertMultiBlockAgg(Opcodes.UAVAR.toString());
	}

	@Test
	public void testMultiBlockProduct() {
		MatrixBlock ref = new MatrixBlock(AGG_ROWS, AGG_COLS, false);
		ref.allocateDenseBlock();
		for(int r = 0; r < AGG_ROWS; r++) {
			for(int c = 0; c < AGG_COLS; c++) {
				double val = 1.0 + 1e-6 * (((r * 13 + c * 7) % 11) - 5);
				ref.set(r, c, val);
			}
		}
		ref.recomputeNonZeros();
		MatrixBlock ldrb = toMultiBlockLDRB(ref, AGG_ROWS_PER_BLOCK);

		AggregateUnaryOperator op1 = InstructionUtils.parseBasicAggregateUnaryOperator(Opcodes.UAM.toString(), 1);
		AggregateUnaryOperator opK = InstructionUtils.parseBasicAggregateUnaryOperator(
			Opcodes.UAM.toString(), PAR_THREADS);

		MatrixBlock expected = ref.aggregateUnaryOperations(op1);
		MatrixBlock actualSeq = ldrb.aggregateUnaryOperations(op1);
		MatrixBlock actualPar = ldrb.aggregateUnaryOperations(opK);

		TestUtils.compareMatrices(expected, actualSeq, 1e-8, "seq-ua*");
		TestUtils.compareMatrices(expected, actualPar, 1e-8, "par-ua*");
	}

	@Test
	public void testParallelPartialAggTaskExceptionPropagation() {
		DenseBlock failingBlock = new DenseBlockLFP64(new int[] {AGG_ROWS, AGG_COLS}) {
			private static final long serialVersionUID = 1L;

			@Override
			public double[] valuesAt(int bix) {
				throw new IllegalStateException("injected worker failure");
			}
		};
		MatrixBlock mb = new MatrixBlock(AGG_ROWS, AGG_COLS, failingBlock);
		mb.setNonZeros((long) AGG_ROWS * AGG_COLS);

		AggregateUnaryOperator opK = InstructionUtils.parseBasicAggregateUnaryOperator(
			Opcodes.UAKP.toString(), PAR_THREADS);
		try {
			LibMatrixAgg.aggregateUnaryMatrix(mb, new MatrixBlock(1, 2, false), opK, PAR_THREADS);
			fail("Expected DMLRuntimeException from failing PartialAggTask");
		}
		catch(DMLRuntimeException ex) {
			assertTrue(ex.getMessage() != null || ex.getCause() != null);
		}
	}

	@Test
	public void testMultiBlockDenseDenseMM() {
		int m = 100;
		int cd = 150;
		int n = 80;
		int rowsPerBlock = 13; // smaller than blocksizeK (24) so b.isContiguous(bk, bkmin-1) is false

		MatrixBlock aRef = MatrixBlock.randOperations(m, cd, 0.9, -2.0, 2.0, "uniform", 11);
		MatrixBlock bRef = MatrixBlock.randOperations(cd, n, 0.9, -2.0, 2.0, "uniform", 13);
		MatrixBlock aLdrb = toMultiBlockLDRB(aRef, rowsPerBlock);
		MatrixBlock bLdrb = toMultiBlockLDRB(bRef, rowsPerBlock);

		MatrixBlock expected = LibMatrixMult.matrixMult(aRef, bRef);
		MatrixBlock actualSeq = LibMatrixMult.matrixMult(aLdrb, bLdrb);
		MatrixBlock actualPar = LibMatrixMult.matrixMult(aLdrb, bLdrb, PAR_THREADS);

		TestUtils.compareMatrices(expected, actualSeq, 1e-8, "mm-seq");
		TestUtils.compareMatrices(expected, actualPar, 1e-8, "mm-par");
	}

	@Test
	public void testMultiBlockDenseDenseMMShortLHS() {
		int m = 4;
		int cd = 250; // > blocksizeK (48), non-multiple of 4 and 13
		int n = 1100; // > blocksizeJ (1024) so bj > 0 is exercised
		int rowsPerBlock = 13;

		MatrixBlock aRef = MatrixBlock.randOperations(m, cd, 0.9, -2.0, 2.0, "uniform", 17);
		MatrixBlock bRef = MatrixBlock.randOperations(cd, n, 0.9, -2.0, 2.0, "uniform", 19);
		MatrixBlock bLdrb = toMultiBlockLDRB(bRef, rowsPerBlock);

		MatrixBlock expected = LibMatrixMult.matrixMult(aRef, bRef);
		MatrixBlock actualPar = LibMatrixMult.matrixMult(aRef, bLdrb, PAR_THREADS);

		TestUtils.compareMatrices(expected, actualPar, 1e-8, "mm-short-lhs");
	}

	@Test
	public void testMultiBlockTransposeSelfLeft() {
		int m = 600;
		int n = 70;
		int rowsPerBlock = 13; // smaller than blocksizeK (24) so a.isContiguous(bk, bkmin-1) is false

		MatrixBlock xRef = MatrixBlock.randOperations(m, n, 0.9, -2.0, 2.0, "uniform", 23);
		MatrixBlock xLdrb = toMultiBlockLDRB(xRef, rowsPerBlock);

		MatrixBlock expected = new MatrixBlock(n, n, false);
		LibMatrixMult.matrixMultTransposeSelf(xRef, expected, true);

		MatrixBlock actualSeq = new MatrixBlock(n, n, false);
		LibMatrixMult.matrixMultTransposeSelf(xLdrb, actualSeq, true);

		MatrixBlock actualPar = new MatrixBlock(n, n, false);
		LibMatrixMult.matrixMultTransposeSelf(xLdrb, actualPar, true, PAR_THREADS);

		TestUtils.compareMatrices(expected, actualSeq, 1e-8, "tsmm-seq");
		TestUtils.compareMatrices(expected, actualPar, 1e-8, "tsmm-par");
	}

	private static void assertMultiBlockAgg(String opcode) {
		AggregateUnaryOperator op1 = InstructionUtils.parseBasicAggregateUnaryOperator(opcode, 1);
		AggregateUnaryOperator opK = InstructionUtils.parseBasicAggregateUnaryOperator(opcode, PAR_THREADS);

		MatrixBlock expected = _aggRef.aggregateUnaryOperations(op1);
		MatrixBlock actualSeq = _aggLdrb.aggregateUnaryOperations(op1);
		MatrixBlock actualPar = _aggLdrb.aggregateUnaryOperations(opK);

		TestUtils.compareMatrices(expected, actualSeq, 1e-8, "seq-" + opcode);
		TestUtils.compareMatrices(expected, actualPar, 1e-8, "par-" + opcode);
	}

	private static MatrixBlock toMultiBlockLDRB(MatrixBlock src, int rowsPerBlock) {
		int rows = src.getNumRows();
		int cols = src.getNumColumns();
		DenseBlock db;
		int savedMaxAlloc = DenseBlockLDRB.MAX_ALLOC;
		try {
			DenseBlockLDRB.MAX_ALLOC = rowsPerBlock * cols;
			db = new DenseBlockLFP64(new int[] {rows, cols});
		}
		finally {
			DenseBlockLDRB.MAX_ALLOC = savedMaxAlloc;
		}
		assertFalse("Expected non-contiguous multi-block DenseBlockLFP64", db.isContiguous());
		assertTrue("Expected at least 3 blocks", db.numBlocks() >= 3);

		for(int r = 0; r < rows; r++) {
			for(int c = 0; c < cols; c++) {
				db.set(r, c, src.get(r, c));
			}
		}
		MatrixBlock out = new MatrixBlock(rows, cols, db);
		out.recomputeNonZeros();
		return out;
	}
}
