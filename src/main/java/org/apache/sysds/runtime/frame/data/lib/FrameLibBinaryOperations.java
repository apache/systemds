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

import org.apache.sysds.common.Types.ValueType;
import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.frame.data.FrameBlock;
import org.apache.sysds.runtime.functionobjects.ValueComparisonFunction;
import org.apache.sysds.runtime.instructions.cp.BooleanObject;
import org.apache.sysds.runtime.instructions.cp.DoubleObject;
import org.apache.sysds.runtime.instructions.cp.IntObject;
import org.apache.sysds.runtime.instructions.cp.ScalarObject;
import org.apache.sysds.runtime.matrix.operators.BinaryOperator;
import org.apache.sysds.runtime.util.UtilFunctions;

public class FrameLibBinaryOperations {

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
			out = executeValueComparisons(frameBlock, that, vcomp, outputData);
		}
		else
			throw new DMLRuntimeException("Unsupported binary operation on frames (only comparisons supported)");

		return out;
	}

	private static FrameBlock executeValueComparisons(FrameBlock frameBlock, FrameBlock that,
		ValueComparisonFunction vcomp, String[][] outputData) {
		for(int i = 0; i < frameBlock.getNumColumns(); i++) {
			if(frameBlock.getSchema()[i] == ValueType.STRING || that.getSchema()[i] == ValueType.STRING) {
				for(int j = 0; j < frameBlock.getNumRows(); j++) {
					if(checkAndSetEmpty(frameBlock, that, outputData, j, i))
						continue;
					String v1 = UtilFunctions.objectToString(frameBlock.get(j, i));
					String v2 = UtilFunctions.objectToString(that.get(j, i));
					outputData[j][i] = String.valueOf(vcomp.compare(v1, v2));
				}
			}
			else if(frameBlock.getSchema()[i] == ValueType.FP64 || that.getSchema()[i] == ValueType.FP64 ||
				frameBlock.getSchema()[i] == ValueType.FP32 || that.getSchema()[i] == ValueType.FP32) {
				for(int j = 0; j < frameBlock.getNumRows(); j++) {
					if(checkAndSetEmpty(frameBlock, that, outputData, j, i))
						continue;
					// TODO: no new Double object and use primitive doube directly?
					// TODO: also, in checkAndSetEmpty we have get, here we hae get! should remove those 4 get!
					ScalarObject so1 = new DoubleObject(Double.parseDouble(frameBlock.get(j, i).toString()));
					ScalarObject so2 = new DoubleObject(Double.parseDouble(that.get(j, i).toString()));
					outputData[j][i] = String.valueOf(vcomp.compare(so1.getDoubleValue(), so2.getDoubleValue()));
				}
			}
			else if(frameBlock.getSchema()[i] == ValueType.INT64 || that.getSchema()[i] == ValueType.INT64 ||
				frameBlock.getSchema()[i] == ValueType.INT32 || that.getSchema()[i] == ValueType.INT32) {
				for(int j = 0; j < frameBlock.getNumRows(); j++) {
					if(checkAndSetEmpty(frameBlock, that, outputData, j, i))
						continue;
					ScalarObject so1 = new IntObject(Integer.parseInt(frameBlock.get(j, i).toString()));
					ScalarObject so2 = new IntObject(Integer.parseInt(that.get(j, i).toString()));
					outputData[j][i] = String.valueOf(vcomp.compare(so1.getLongValue(), so2.getLongValue()));
				}
			}
			else {
				for(int j = 0; j < frameBlock.getNumRows(); j++) {
					if(checkAndSetEmpty(frameBlock, that, outputData, j, i))
						continue;
					ScalarObject so1 = new BooleanObject(Boolean.parseBoolean(frameBlock.get(j, i).toString()));
					ScalarObject so2 = new BooleanObject(Boolean.parseBoolean(that.get(j, i).toString()));
					outputData[j][i] = String.valueOf(vcomp.compare(so1.getBooleanValue(), so2.getBooleanValue()));
				}
			}
		}
		// TODO: can we also remove these conversions, and instead, use boolean type from the first rather than string[][]?
		return new FrameBlock(UtilFunctions.nCopies(frameBlock.getNumColumns(), ValueType.BOOLEAN), outputData);
	}

	private static boolean checkAndSetEmpty(FrameBlock fb1, FrameBlock fb2, String[][] out, int r, int c) {
		if(fb1.get(r, c) == null || fb2.get(r, c) == null) {
			out[r][c] = (fb1.get(r, c) == null && fb2.get(r, c) == null) ? "true" : "false"; // //TODO: no get call again! upper line does this
			return true;
		}
		return false;
	}
}
