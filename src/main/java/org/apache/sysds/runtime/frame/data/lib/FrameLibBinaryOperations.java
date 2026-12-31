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

package org.apache.sysds.runtime.frame.data.lib;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;

import org.apache.sysds.common.Types.ValueType;
import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.frame.data.FrameBlock;
import org.apache.sysds.runtime.functionobjects.ValueComparisonFunction;
import org.apache.sysds.runtime.matrix.operators.BinaryOperator;
import org.apache.sysds.runtime.util.CommonThreadPool;
import org.apache.sysds.runtime.util.UtilFunctions;

public class FrameLibBinaryOperations {

	public static int PAR_ROW_THRESHOLD = 1024;

	private FrameLibBinaryOperations() {
		// private constructor.
	}

	/**
	 * This method performs the value comparison on two frames if the values in both frames are equal, not equal, less
	 * than, greater than, less than/greater than and equal to the output frame will store boolean value for each each
	 * comparison
	 *
	 * @param frameBlock frame block of lhs of m * n dimensions
	 * @param bop        binary operator
	 * @param that       frame block of rhs of m * n dimensions
	 * @param out        output frame block
	 * @return a boolean frameBlock
	 */
	public static FrameBlock binaryOperations(FrameBlock frameBlock, BinaryOperator bop, FrameBlock that,
		FrameBlock out) {
		if(frameBlock.getNumColumns() != that.getNumColumns() && frameBlock.getNumRows() != that.getNumColumns()) // TODO: second comparision is wrong i guess! one is row and the other is columns
			throw new DMLRuntimeException("Frame dimension mismatch " + frameBlock.getNumRows() + " * "
				+ frameBlock.getNumColumns() + " != " + that.getNumRows() + " * " + that.getNumColumns());
		String[][] outputData = new String[frameBlock.getNumRows()][frameBlock.getNumColumns()];
		// compare output value, incl implicit type promotion if necessary
		if(bop.fn instanceof ValueComparisonFunction) {
			ValueComparisonFunction vcomp = (ValueComparisonFunction) bop.fn;
			out = executeValueComparisons(frameBlock, that, vcomp, outputData, bop.getNumThreads());
		}
		else
			throw new DMLRuntimeException("Unsupported binary operation on frames (only comparisons supported)");

		return out;
	}

	private static FrameBlock executeValueComparisons(FrameBlock frameBlock, FrameBlock that,
		ValueComparisonFunction vcomp, String[][] outputData, int k) {
		if(k <= 1 || frameBlock.getNumColumns() <= 1)
			executeValueComparisonsSingleThread(frameBlock, that, vcomp, outputData);
		else
			executeValueComparisonsMultiThread(frameBlock, that, vcomp, outputData, k);
		// TODO: we can also remove these conversions, and instead, use boolean type from the first rather than string[][]. benchmarked it and it has good effect.
		return new FrameBlock(UtilFunctions.nCopies(frameBlock.getNumColumns(), ValueType.BOOLEAN), outputData);
	}

	private static void executeValueComparisonsSingleThread(FrameBlock frameBlock, FrameBlock that,
		ValueComparisonFunction vcomp, String[][] outputData) {
		for(int i = 0; i < frameBlock.getNumColumns(); i++)
			executeValueComparisons(frameBlock, that, vcomp, outputData, i, 0, frameBlock.getNumRows());
	}

	private static void executeValueComparisonsMultiThread(FrameBlock frameBlock, FrameBlock that,
		ValueComparisonFunction vcomp, String[][] outputData, int k) {
		final int nCol = frameBlock.getNumColumns();
		final int nRow = frameBlock.getNumRows();
		final ExecutorService pool = CommonThreadPool.get(k);
		final List<Future<?>> f = new ArrayList<>();
		try {
			final int rowThreads = Math.max(1, (k * 2) / nCol);
			final int block = Math.max(((nRow / rowThreads) / 64) * 64, PAR_ROW_THRESHOLD);
			for(int i = 0; i < nCol; i++) {
				final int c = i; // final col variable for task
				for(int r = 0; r < nRow; r += block) {
					final int rl = r;
					final int ru = Math.min(nRow, r + block);
					f.add(pool.submit(() -> executeValueComparisons(frameBlock, that, vcomp, outputData, c, rl, ru)));
				}
			}
			for(Future<?> e : f)
				e.get();
		}
		catch(ExecutionException e) {
			throw new DMLRuntimeException(e);
		}
		catch(InterruptedException e) {
			Thread.currentThread().interrupt();
			throw new DMLRuntimeException(e);
		}
		finally {
			pool.shutdown();
		}
	}

	private static void executeValueComparisons(FrameBlock frameBlock, FrameBlock that,
		ValueComparisonFunction vcomp, String[][] outputData, int i, int rl, int ru) {
		if(frameBlock.getSchema()[i] == ValueType.STRING || that.getSchema()[i] == ValueType.STRING) {
			for(int j = rl; j < ru; j++) {
				Object v1 = frameBlock.get(j, i);
				Object v2 = that.get(j, i);
				if(checkAndSetEmpty(v1, v2, outputData, j, i))
					continue;
				String s1 = UtilFunctions.objectToString(v1);
				String s2 = UtilFunctions.objectToString(v2);
				outputData[j][i] = String.valueOf(vcomp.compare(s1, s2));
			}
		}
		else if(frameBlock.getSchema()[i] == ValueType.FP64 || that.getSchema()[i] == ValueType.FP64 ||
			frameBlock.getSchema()[i] == ValueType.FP32 || that.getSchema()[i] == ValueType.FP32) {
			for(int j = rl; j < ru; j++) {
				Object v1 = frameBlock.get(j, i);
				Object v2 = that.get(j, i);
				if(checkAndSetEmpty(v1, v2, outputData, j, i))
					continue;
				double d1 = Double.parseDouble(v1.toString());
				double d2 = Double.parseDouble(v2.toString());
				outputData[j][i] = String.valueOf(vcomp.compare(d1, d2));
			}
		}
		else if(frameBlock.getSchema()[i] == ValueType.INT64 || that.getSchema()[i] == ValueType.INT64 ||
			frameBlock.getSchema()[i] == ValueType.INT32 || that.getSchema()[i] == ValueType.INT32) {
			for(int j = rl; j < ru; j++) {
				Object v1 = frameBlock.get(j, i);
				Object v2 = that.get(j, i);
				if(checkAndSetEmpty(v1, v2, outputData, j, i))
					continue;
				long l1 = Integer.parseInt(v1.toString());
				long l2 = Integer.parseInt(v2.toString());
				outputData[j][i] = String.valueOf(vcomp.compare(l1, l2));
			}
		}
		else {
			for(int j = rl; j < ru; j++) {
				Object v1 = frameBlock.get(j, i);
				Object v2 = that.get(j, i);
				if(checkAndSetEmpty(v1, v2, outputData, j, i))
					continue;
				boolean b1 = Boolean.parseBoolean(v1.toString());
				boolean b2 = Boolean.parseBoolean(v2.toString());
				outputData[j][i] = String.valueOf(vcomp.compare(b1, b2));
			}
		}
	}

	private static boolean checkAndSetEmpty(Object v1, Object v2, String[][] out, int r, int c) {
		if(v1 == null || v2 == null) {
			out[r][c] = (v1 == null && v2 == null) ? "true" : "false";
			return true;
		}
		return false;
	}
}
