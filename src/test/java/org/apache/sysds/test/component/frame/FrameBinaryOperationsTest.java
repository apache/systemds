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

package org.apache.sysds.test.component.frame;

import static org.junit.Assert.assertEquals;

import java.util.Objects;

import org.apache.sysds.common.Types.ValueType;
import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.frame.data.FrameBlock;
import org.apache.sysds.runtime.frame.data.lib.FrameLibBinaryOperations;
import org.apache.sysds.runtime.functionobjects.Equals;
import org.apache.sysds.runtime.functionobjects.LessThan;
import org.apache.sysds.runtime.functionobjects.ValueFunction;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.runtime.matrix.operators.BinaryOperator;
import org.apache.sysds.runtime.util.DataConverter;
import org.apache.sysds.runtime.util.UtilFunctions;
import org.apache.sysds.test.TestUtils;
import org.junit.Test;

public class FrameBinaryOperationsTest {

	// more rows than FrameLibBinaryOperations.PAR_ROW_THRESHOLD, to get several row blocks per column
	private static final int rows = 3000;

	@Test
	public void testEqualsMultiThread() {
		MatrixBlock ma = TestUtils.generateTestMatrixBlock(rows, 2, 0, 2, 1.0, 7);
		MatrixBlock mb = TestUtils.generateTestMatrixBlock(rows, 2, 0, 2, 1.0, 8);
		FrameBlock a = DataConverter.convertToFrameBlock(ma, ValueType.INT32);
		FrameBlock b = DataConverter.convertToFrameBlock(mb, ValueType.INT32);
		FrameBlock ret = compare(a, b, Equals.getEqualsFnObject(), 4);
		for(int c = 0; c < 2; c++)
			for(int r = 0; r < rows; r++)
				assertEquals(Objects.equals(a.get(r, c), b.get(r, c)), ret.get(r, c));
	}

	@Test
	public void testEqualsSingleColumn() {
		MatrixBlock ma = TestUtils.generateTestMatrixBlock(rows, 1, 0, 2, 1.0, 7);
		MatrixBlock mb = TestUtils.generateTestMatrixBlock(rows, 1, 0, 2, 1.0, 8);
		FrameBlock a = DataConverter.convertToFrameBlock(ma, ValueType.INT32);
		FrameBlock b = DataConverter.convertToFrameBlock(mb, ValueType.INT32);
		FrameBlock ret = compare(a, b, Equals.getEqualsFnObject(), 4);
		for(int r = 0; r < rows; r++)
			assertEquals(Objects.equals(a.get(r, 0), b.get(r, 0)), ret.get(r, 0));
	}

	@Test
	public void testMixedTypesWithNullsSingleAndMultiThread() {
		ValueType[] schema1 = {ValueType.FP64, ValueType.FP32, ValueType.INT32, ValueType.STRING, ValueType.BOOLEAN};
		ValueType[] schema2 = {ValueType.INT32, ValueType.FP64, ValueType.INT32, ValueType.STRING, ValueType.BOOLEAN};
		FrameBlock a = TestUtils.generateRandomFrameBlock(rows, schema1, 7, 0.1);
		FrameBlock b = TestUtils.generateRandomFrameBlock(rows, schema2, 8, 0.1);
		for(ValueFunction fn : new ValueFunction[] {Equals.getEqualsFnObject(), LessThan.getLessThanFnObject()})
			TestUtils.compareFrames(compare(a, b, fn, 1), compare(a, b, fn, 4), false);
	}

	@Test
	public void testNullHandling() {
		ValueType[] schema = {ValueType.STRING};
		FrameBlock a = new FrameBlock(schema, new String[][] {{null}, {null}, {"a"}});
		FrameBlock b = new FrameBlock(schema, new String[][] {{null}, {"a"}, {null}});
		FrameBlock ret = compare(a, b, Equals.getEqualsFnObject(), 1);
		assertEquals(true, ret.get(0, 0));
		assertEquals(false, ret.get(1, 0));
		assertEquals(false, ret.get(2, 0));
	}

	@Test(expected = DMLRuntimeException.class)
	public void testTaskFailureMultiThread() {
		// INT32 vs BOOLEAN is compared as integers, which fails to parse the boolean values
		FrameBlock a = TestUtils.generateRandomFrameBlock(rows, UtilFunctions.nCopies(2, ValueType.INT32), 7);
		FrameBlock b = TestUtils.generateRandomFrameBlock(rows, UtilFunctions.nCopies(2, ValueType.BOOLEAN), 8);
		compare(a, b, Equals.getEqualsFnObject(), 4);
	}


	private static FrameBlock compare(FrameBlock a, FrameBlock b, ValueFunction fn, int k) {
		return FrameLibBinaryOperations.binaryOperations(a, new BinaryOperator(fn, k), b, null);
	}
}
