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

package org.apache.sysds.test.functions.updateinplace;

import java.util.HashMap;

import org.apache.sysds.common.Types;
import org.apache.sysds.common.Types.FileFormat;
import org.apache.sysds.common.Types.ValueType;
import org.apache.sysds.hops.OptimizerUtils;
import org.apache.sysds.runtime.controlprogram.caching.MatrixObject;
import org.apache.sysds.runtime.controlprogram.context.ExecutionContext;
import org.apache.sysds.runtime.controlprogram.context.ExecutionContextFactory;
import org.apache.sysds.runtime.data.DenseBlockFP64DEDUP;
import org.apache.sysds.runtime.instructions.cp.ListObject;
import org.apache.sysds.runtime.instructions.cp.UnaryCPInstruction;
import org.apache.sysds.runtime.instructions.cp.UnaryFrameCPInstruction;
import org.apache.sysds.runtime.instructions.cp.UnaryScalarCPInstruction;
import org.apache.sysds.runtime.instructions.fed.UnaryMatrixFEDInstruction;
import org.apache.sysds.runtime.matrix.operators.UnaryOperator;
import org.apache.sysds.runtime.lineage.LineageCache;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.runtime.matrix.data.MatrixValue;
import org.apache.sysds.runtime.meta.MatrixCharacteristics;
import org.apache.sysds.runtime.meta.MetaDataFormat;
import org.apache.sysds.test.AutomatedTestBase;
import org.apache.sysds.test.TestConfiguration;
import org.apache.sysds.test.TestUtils;
import org.junit.Assert;
import org.junit.Test;


public class UnaryUpdateInPlaceTest extends AutomatedTestBase{
	private final static String TEST_NAME = "UnaryUpdateInplace";
	private final static String TEST_NAME_EXTENDED = "UnaryUpdateInplaceExtended";
	private final static String TEST_NAME_COLLISION = "UnaryUpdateInplaceLineageCollision";
	private final static String TEST_NAME_NAMED_ALIAS = "UnaryUpdateInplaceNamedAlias";
	private final static String TEST_DIR = "functions/updateinplace/";
	private final static String TEST_CLASS_DIR = TEST_DIR + UnaryUpdateInPlaceTest.class.getSimpleName() + "/";
	private final static double eps = 1e-3;

	@Override
	public void setUp() {
		TestUtils.clearAssertionInformation();
		addTestConfiguration(TEST_NAME, new TestConfiguration(TEST_CLASS_DIR, TEST_NAME, new String[]{"B",}));
		addTestConfiguration(TEST_NAME_EXTENDED,
			new TestConfiguration(TEST_CLASS_DIR, TEST_NAME_EXTENDED, new String[]{"Out"}));
		addTestConfiguration(TEST_NAME_COLLISION,
			new TestConfiguration(TEST_CLASS_DIR, TEST_NAME_COLLISION, new String[]{"Out"}));
		addTestConfiguration(TEST_NAME_NAMED_ALIAS,
      new TestConfiguration(TEST_CLASS_DIR, TEST_NAME_NAMED_ALIAS, new String[]{"Out"}));
	}

	@Test
	public void testInPlace() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME, false);
	}

	@Test
	public void testExtendedUnaryOpsInPlace() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_EXTENDED, false);
	}

	@Test
	public void testInPlaceWithLineageReuse() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_EXTENDED, true);
	}

	@Test
	public void testLineageCacheInputCollision() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_COLLISION, true);
	}

	@Test
	public void testNamedVarAndAliasInPlace() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_NAMED_ALIAS, false);
	}

	@Test
	public void testUnaryInPlaceRefCountGuards() {
		ExecutionContext ec = ExecutionContextFactory.createContext();
		MatrixBlock mb1 = new MatrixBlock(10, 10, 1.7);
		MatrixObject mo1 = new MatrixObject(ValueType.FP64, "A_tmp",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY), mb1);
		MatrixObject moB = new MatrixObject(ValueType.FP64, "B_tmp",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY));
		ec.setVariable("A", mo1);
		ec.setVariable("B", moB);
		UnaryCPInstruction inst = UnaryCPInstruction.parseInstruction(
			"CP°round°A·MATRIX·FP64°B·MATRIX·FP64°1°true");
		inst.processInstruction(ec);
		MatrixBlock out1 = ec.getMatrixObject("B").acquireReadAndRelease();
		Assert.assertSame("Expected in-place reuse when single ref exists", mb1, out1);
		Assert.assertEquals("Dead input must detach so refCount stays 1", 1, out1.getRefCount());

		// Chained unary op without intermediate rmvar must still reuse in-place
		MatrixObject moChain = new MatrixObject(ValueType.FP64, "B2_tmp",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY));
		ec.setVariable("B2", moChain);
		UnaryCPInstruction instChain = UnaryCPInstruction.parseInstruction(
			"CP°abs°B·MATRIX·FP64°B2·MATRIX·FP64°1°true");
		instChain.processInstruction(ec);
		MatrixBlock outChain = ec.getMatrixObject("B2").acquireReadAndRelease();
		Assert.assertSame("Expected chained in-place reuse", mb1, outChain);
		Assert.assertEquals(2.0, outChain.get(0, 0), 1e-9);

		// Alias via ListObject must prevent in-place mutation
		MatrixBlock mb2 = new MatrixBlock(10, 10, 2.6);
		MatrixObject mo2 = new MatrixObject(ValueType.FP64, "C_tmp",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY), mb2);
		MatrixObject moD = new MatrixObject(ValueType.FP64, "D_tmp",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY));
		ec.setVariable("C", mo2);
		ec.setVariable("D", moD);
		ec.setVariable("L", new ListObject(new MatrixObject[] {mo2}));
		UnaryCPInstruction inst2 = UnaryCPInstruction.parseInstruction(
			"CP°round°C·MATRIX·FP64°D·MATRIX·FP64°1°true");
		inst2.processInstruction(ec);
		MatrixBlock out2 = ec.getMatrixObject("D").acquireReadAndRelease();
		Assert.assertNotSame("ListObject reference must prevent in-place reuse", mb2, out2);
		Assert.assertEquals(2.6, mb2.get(0, 0), 1e-9);
		Assert.assertEquals(3.0, out2.get(0, 0), 1e-9);

		// Pinned MatrixObject (cleanup disabled) must prevent in-place mutation
		MatrixBlock mb3 = new MatrixBlock(10, 10, 4.6);
		MatrixObject mo3 = new MatrixObject(ValueType.FP64, "E_tmp",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY), mb3);
		mo3.enableCleanup(false);
		MatrixObject moF = new MatrixObject(ValueType.FP64, "F_tmp",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY));
		ec.setVariable("E", mo3);
		ec.setVariable("F", moF);
		UnaryCPInstruction inst3 = UnaryCPInstruction.parseInstruction(
			"CP°round°E·MATRIX·FP64°F·MATRIX·FP64°1°true");
		inst3.processInstruction(ec);
		MatrixBlock out3 = ec.getMatrixObject("F").acquireReadAndRelease();
		Assert.assertNotSame("Pinned input must prevent in-place reuse", mb3, out3);
		Assert.assertEquals(4.6, mb3.get(0, 0), 1e-9);
		Assert.assertEquals(5.0, out3.get(0, 0), 1e-9);
		Assert.assertEquals(1, mb3.getRefCount());

		// Deduplicated dense block must not run in-place (valuesAt returns a copy)
		MatrixBlock mbDedup = new MatrixBlock(4, 2, false, 0, true);
		mbDedup.allocateDenseBlock(true, true);
		DenseBlockFP64DEDUP dedup = (DenseBlockFP64DEDUP) mbDedup.getDenseBlock();
		dedup.setEmbeddingSize(2);
		double[] sharedRow = new double[] {1.7, 2.6};
		for(int r = 0; r < 4; r++)
			dedup.setDedupDirectly(r, sharedRow);
		mbDedup.setNonZeros(8);
		MatrixObject moDedup = new MatrixObject(ValueType.FP64, "G_tmp",
			new MetaDataFormat(new MatrixCharacteristics(4, 2, 1000, 8), FileFormat.BINARY), mbDedup);
		MatrixObject moH = new MatrixObject(ValueType.FP64, "H_tmp",
			new MetaDataFormat(new MatrixCharacteristics(4, 2, 1000, 8), FileFormat.BINARY));
		ec.setVariable("G", moDedup);
		ec.setVariable("H", moH);
		UnaryCPInstruction inst4 = UnaryCPInstruction.parseInstruction(
			"CP°round°G·MATRIX·FP64°H·MATRIX·FP64°1°true");
		inst4.processInstruction(ec);
		MatrixBlock out4 = ec.getMatrixObject("H").acquireReadAndRelease();
		Assert.assertNotSame("DenseBlockFP64DEDUP must not run in-place", mbDedup, out4);
		Assert.assertEquals(2.0, out4.get(0, 0), 1e-9);
		Assert.assertEquals(3.0, out4.get(3, 1), 1e-9);
	}

	@Test
	public void testUnaryInstructionParsingWithInPlaceFlag() {
		UnaryMatrixFEDInstruction fedRound = UnaryMatrixFEDInstruction.parseInstruction(
			"FED°round°A·MATRIX·FP64°B·MATRIX·FP64°4°true°FOUT");
		Assert.assertEquals("round", fedRound.getOpcode());
		UnaryOperator roundOp = (UnaryOperator) fedRound.getOperator();
		Assert.assertEquals(4, roundOp.getNumThreads());
		Assert.assertTrue(roundOp.isInplace());

		UnaryMatrixFEDInstruction fedNot = UnaryMatrixFEDInstruction.parseInstruction(
			"FED°!°A·MATRIX·FP64°B·MATRIX·FP64°2°true°LOUT");
		Assert.assertEquals("!", fedNot.getOpcode());
		UnaryOperator notOp = (UnaryOperator) fedNot.getOperator();
		Assert.assertEquals(2, notOp.getNumThreads());
		Assert.assertTrue(notOp.isInplace());

		UnaryCPInstruction cpFrame = UnaryCPInstruction.parseInstruction(
			"CP°isna°F1·FRAME·STRING°F2·FRAME·BOOLEAN°1°false");
		Assert.assertTrue(cpFrame instanceof UnaryFrameCPInstruction);

		UnaryCPInstruction cpScalar = UnaryCPInstruction.parseInstruction(
			"CP°abs°s1·SCALAR·FP64°s2·SCALAR·FP64°1°false");
		Assert.assertTrue(cpScalar instanceof UnaryScalarCPInstruction);
	}

	
	private void runInPlaceTest(Types.ExecType instType, String testName, boolean lineageReuse) {
		Types.ExecMode platformOld = setExecMode(instType);
		boolean oldFlag = OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE;
		
		try {
			loadTestConfiguration(getTestConfiguration(testName));
			String HOME = SCRIPT_DIR + TEST_DIR;
			fullDMLScriptName = HOME + testName + ".dml";
			programArgs = lineageReuse
				? new String[]{"-explain", "-lineage", "reuse_full", "-nvargs", "Out=" + output("Out")}
				: new String[]{"-explain", "-nvargs", "Out=" + output("Out")};

			if(lineageReuse)
				LineageCache.resetCache();
			OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE = true;
			runTest(true, false, null, -1);
			HashMap<MatrixValue.CellIndex, Double> dmlfileOut1 = readDMLMatrixFromOutputDir("Out");
			if(lineageReuse)
				LineageCache.resetCache();
			OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE = false;
			runTest(true, false, null, -1);
			HashMap<MatrixValue.CellIndex, Double> dmlfileOut2 = readDMLMatrixFromOutputDir("Out");

			//compare matrices
			TestUtils.compareMatrices(dmlfileOut1,dmlfileOut2,eps,"Stat-DML1","Stat-DML2");
		}
		catch(Exception e) {
			Assert.fail(e.getMessage());
		}
		finally {
			rtplatform = platformOld;
			OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE = oldFlag;
		}
	}
}
