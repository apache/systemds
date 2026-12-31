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

import java.io.File;
import java.util.HashMap;
import java.util.regex.Pattern;

import org.apache.sysds.common.Types;
import org.apache.sysds.hops.OptimizerUtils;
import org.apache.sysds.runtime.lineage.LineageCache;
import org.apache.sysds.runtime.lineage.LineageCacheStatistics;
import org.apache.sysds.runtime.matrix.data.MatrixValue;
import org.apache.sysds.test.AutomatedTestBase;
import org.apache.sysds.test.TestConfiguration;
import org.apache.sysds.test.TestUtils;
import org.junit.Assert;
import org.junit.Test;

public class UnaryUpdateInPlaceTest extends AutomatedTestBase {
	private final static String TEST_NAME = "UnaryUpdateInplace";
	private final static String TEST_NAME_EXTENDED = "UnaryUpdateInplaceExtended";
	private final static String TEST_NAME_COLLISION = "UnaryUpdateInplaceLineageCollision";
	private final static String TEST_NAME_LINEAGE_CACHING = "UnaryUpdateInplaceLineageCaching";
	private final static String TEST_NAME_NAMED_ALIAS = "UnaryUpdateInplaceNamedAlias";
	private final static String TEST_NAME_REPRESENTATIONS = "UnaryUpdateInplaceRepresentations";
	private final static String TEST_NAME_PARFOR = "UnaryUpdateInplaceParfor";
	private final static String TEST_NAME_ISSUE = "UnaryUpdateInplaceIssueExample";
	private final static String TEST_DIR = "functions/updateinplace/";
	private final static String TEST_CLASS_DIR = TEST_DIR + UnaryUpdateInPlaceTest.class.getSimpleName() + "/";
	private final static File CUSTOM_CONF_FILE = new File("src/test/resources/conf/unary-inplace-conf.xml");
	private final static double eps = 1e-3;

	private boolean _useCustomConf = false;

	@Override
	public void setUp() {
		TestUtils.clearAssertionInformation();
		addTestConfiguration(TEST_NAME, new TestConfiguration(TEST_CLASS_DIR, TEST_NAME, new String[] {"B"}));
		addTestConfiguration(TEST_NAME_EXTENDED,
			new TestConfiguration(TEST_CLASS_DIR, TEST_NAME_EXTENDED, new String[] {"Out"}));
		addTestConfiguration(TEST_NAME_COLLISION,
			new TestConfiguration(TEST_CLASS_DIR, TEST_NAME_COLLISION, new String[] {"Out"}));
		addTestConfiguration(TEST_NAME_LINEAGE_CACHING,
			new TestConfiguration(TEST_CLASS_DIR, TEST_NAME_LINEAGE_CACHING, new String[] {"Out"}));
		addTestConfiguration(TEST_NAME_NAMED_ALIAS,
			new TestConfiguration(TEST_CLASS_DIR, TEST_NAME_NAMED_ALIAS, new String[] {"Out"}));
		addTestConfiguration(TEST_NAME_REPRESENTATIONS,
			new TestConfiguration(TEST_CLASS_DIR, TEST_NAME_REPRESENTATIONS, new String[] {"Out"}));
		addTestConfiguration(TEST_NAME_PARFOR,
			new TestConfiguration(TEST_CLASS_DIR, TEST_NAME_PARFOR, new String[] {"Out"}));
		addTestConfiguration(TEST_NAME_ISSUE,
			new TestConfiguration(TEST_CLASS_DIR, TEST_NAME_ISSUE, new String[] {"Out"}));
	}

	@Override
	protected File getConfigTemplateFile() {
		return _useCustomConf ? CUSTOM_CONF_FILE : super.getConfigTemplateFile();
	}

	@Test
	public void testInPlace() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME, false, false, false);
	}

	@Test
	public void testExtendedUnaryOpsInPlace() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_EXTENDED, false, false, false);
	}

	@Test
	public void testInPlaceWithLineageReuse() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_EXTENDED, true, false, false);
	}

	@Test
	public void testLineageCacheCollisionAndReuse() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_COLLISION, true, true, false);
	}

	@Test
	public void testLineageSharedCachingWithCustomConfig() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_LINEAGE_CACHING, true, true, true);
	}

	@Test
	public void testNamedVarAliasAndCopyShallowInPlace() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_NAMED_ALIAS, false, false, false);
	}

	@Test
	public void testRepresentationsInPlace() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_REPRESENTATIONS, false, false, true);
	}

	@Test
	public void testParforSharedInputUnaryInPlace() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_PARFOR, false, false, false);
	}

	@Test
	public void testParforSharedInputUnaryInPlaceWithLineage() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_PARFOR, true, false, false);
	}

	@Test
	public void testIssueExampleRoundInPlace() {
		Types.ExecMode platformOld = setExecMode(Types.ExecType.CP);
		boolean oldFlag = OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE;
		try {
			loadTestConfiguration(getTestConfiguration(TEST_NAME_ISSUE));
			fullDMLScriptName = SCRIPT_DIR + TEST_DIR + TEST_NAME_ISSUE + ".dml";
			programArgs = new String[] {"-explain", "-nvargs", "Out=" + output("Out")};
			setOutputBuffering(true);

			OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE = true;
			String explainInPlace = runTest(true, false, null, -1).toString();
			HashMap<MatrixValue.CellIndex, Double> outInPlace = readDMLMatrixFromOutputDir("Out");

			OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE = false;
			String explainCopy = runTest(true, false, null, -1).toString();
			HashMap<MatrixValue.CellIndex, Double> outCopy = readDMLMatrixFromOutputDir("Out");

			Pattern roundInPlace = Pattern.compile("CP round .* true\\s*$", Pattern.MULTILINE);
			Assert.assertTrue("round(A) must be compiled in-place:\n" + explainInPlace,
				roundInPlace.matcher(explainInPlace).find());
			Assert.assertFalse(roundInPlace.matcher(explainCopy).find());
			TestUtils.compareMatrices(outInPlace, outCopy, eps, "InPlace", "Copy");
		}
		finally {
			setOutputBuffering(false);
			rtplatform = platformOld;
			OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE = oldFlag;
		}
	}

	private void runInPlaceTest(Types.ExecType instType, String testName,
		boolean lineageReuse, boolean expectLineageHits, boolean customConf)
	{
		Types.ExecMode platformOld = setExecMode(instType);
		boolean oldFlag = OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE;
		_useCustomConf = customConf;

		try {
			loadTestConfiguration(getTestConfiguration(testName));
			String HOME = SCRIPT_DIR + TEST_DIR;
			fullDMLScriptName = HOME + testName + ".dml";
			programArgs = lineageReuse
				? new String[] {"-stats", "-lineage", "reuse_full", "-nvargs", "Out=" + output("Out")}
				: new String[] {"-explain", "-nvargs", "Out=" + output("Out")};

			if(lineageReuse) {
				LineageCache.resetCache();
				LineageCacheStatistics.reset();
			}
			OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE = true;
			runTest(true, false, null, -1);
			long hitsInPlace = LineageCacheStatistics.getInstHits();
			HashMap<MatrixValue.CellIndex, Double> dmlfileOut1 = readDMLMatrixFromOutputDir("Out");

			if(lineageReuse) {
				LineageCache.resetCache();
				LineageCacheStatistics.reset();
			}
			OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE = false;
			runTest(true, false, null, -1);
			HashMap<MatrixValue.CellIndex, Double> dmlfileOut2 = readDMLMatrixFromOutputDir("Out");

			TestUtils.compareMatrices(dmlfileOut1, dmlfileOut2, eps, "Stat-DML1", "Stat-DML2");
			if(expectLineageHits)
				Assert.assertTrue("Expected lineage instruction reuse hits with in-place unary enabled",
					hitsInPlace > 0);
		}
		catch(Exception e) {
			Assert.fail(e.getMessage());
		}
		finally {
			_useCustomConf = false;
			rtplatform = platformOld;
			OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE = oldFlag;
		}
	}
}
