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

package org.apache.sysds.test.functions.rewrite;

import java.util.Arrays;
import java.util.HashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.apache.sysds.hops.OptimizerUtils;
import org.apache.sysds.hops.recompile.Recompiler;
import org.apache.sysds.runtime.matrix.data.MatrixValue.CellIndex;
import org.apache.sysds.test.AutomatedTestBase;
import org.apache.sysds.test.TestConfiguration;
import org.apache.sysds.test.TestUtils;
import org.junit.Assert;
import org.junit.Test;

public class RewriteMatrixMultChainOptTransposeChinTest extends AutomatedTestBase {

	private static final String TEST_NAME = "RewriteMMChainTestTransposeChin";
	protected static final int TEST_VARIANTS = 10;
	private static final String TEST_DIR = "functions/rewrite/";
	private static final String TEST_CLASS_DIR = TEST_DIR
		+ RewriteMatrixMultChainOptTransposeChinTest.class.getSimpleName() + "/";

	private static final double eps = 1e-10;

	@Override
	public void setUp() {
		TestUtils.clearAssertionInformation();
		for(int i = 1; i <= TEST_VARIANTS; i++)
			addTestConfiguration(TEST_NAME + i,
				new TestConfiguration(TEST_CLASS_DIR, TEST_NAME + i, new String[] {"R"}));
	}

	@Test
	public void test1() {
		testMMChainTransposeChin(TEST_NAME + "1");
	}

	@Test
	public void test2() {
		testMMChainTransposeChin(TEST_NAME + "2");
	}

	@Test
	public void test3() {
		testMMChainTransposeChin(TEST_NAME + "3");
	}

	@Test
	public void test4() {
		testMMChainTransposeChin(TEST_NAME + "4");
	}

	@Test // push down transpositions
	public void test5() {
		testMMChainTransposeChin(TEST_NAME + "5");
	}

	@Test // cancel transpositions
	public void test6() {
		testMMChainTransposeChin(TEST_NAME + "6");
	}

	@Test // opt has a global transposition
	public void test7() {
		testMMChainTransposeChin(TEST_NAME + "7");
	}

	@Test // nested transposition
	public void test8() {
		testMMChainTransposeChin(TEST_NAME + "8");
	}

	@Test // chin simple
	public void test9() {
		testMMChainTransposeChin(TEST_NAME + "9");
	}

	@Test // chin backwards
	public void test10() {
		testMMChainTransposeChin(TEST_NAME + "10");
	}

	private void testMMChainTransposeChin(String testname) {
		boolean oldFlagChin = OptimizerUtils.ALLOW_TRANSPOSE_CHIN_MMCHAIN_REWRITES;
		boolean oldFlagT1 = OptimizerUtils.ALLOW_TRANSPOSE_MMCHAIN_REWRITES;
		boolean oldFlagT2 = OptimizerUtils.ALLOW_NEW_MMCHAIN_REWRITE;
		try {
			TestConfiguration config = getTestConfiguration(testname);
			loadTestConfiguration(config);

			String HOME = SCRIPT_DIR + TEST_DIR;
			fullDMLScriptName = HOME + testname + ".dml";
			programArgs = new String[] {"-explain", "hops", "-stats", "-args", output("R")};
			fullRScriptName = HOME + testname + ".R";
			rCmd = getRCmd(inputDir(), expectedDir());

			setOutputBuffering(true);

			OptimizerUtils.ALLOW_TRANSPOSE_CHIN_MMCHAIN_REWRITES = true;

			// execute tests
			String output = runTest(true, false, null, -1).toString();
			runRScript(true);

			// compare matrices
			HashMap<CellIndex, Double> dmlfile = readDMLMatrixFromOutputDir("R");
			HashMap<CellIndex, Double> rfile = readRMatrixFromExpectedDir("R");
			Assert.assertTrue(TestUtils.compareMatrices(dmlfile, rfile, eps, "Stat-DML", "Stat-R"));

			long chinFlops = countFlops(output);

			OptimizerUtils.ALLOW_TRANSPOSE_CHIN_MMCHAIN_REWRITES = false;

			long originalFlops = runKernel(false, false, rfile);
			long t1Flops = runKernel(true, false, rfile);
			long t2Flops = runKernel(false, true, rfile);

			Assert.assertTrue("CHIN has more FLOPs than ORIGINAL: " + chinFlops + " > " + originalFlops,
				chinFlops <= originalFlops);
			Assert.assertTrue("CHIN has more FLOPs than T1: " + chinFlops + " > " + t1Flops,
				chinFlops <= t1Flops);
			Assert.assertTrue("CHIN has more FLOPs than T2: " + chinFlops + " > " + t2Flops,
				chinFlops <= t2Flops);
		}
		finally {
			OptimizerUtils.ALLOW_TRANSPOSE_CHIN_MMCHAIN_REWRITES = oldFlagChin;
			OptimizerUtils.ALLOW_NEW_MMCHAIN_REWRITE = oldFlagT1;
			OptimizerUtils.ALLOW_TRANSPOSE_MMCHAIN_REWRITES = oldFlagT2;
			Recompiler.reinitRecompiler();
		}
	}

	private long runKernel(boolean t1, boolean t2, HashMap<CellIndex, Double> rfile) {
		OptimizerUtils.ALLOW_TRANSPOSE_MMCHAIN_REWRITES = t1;
		OptimizerUtils.ALLOW_NEW_MMCHAIN_REWRITE = t2;
		try {
			String output = runTest(true, false, null, -1).toString();
			HashMap<CellIndex, Double> dmlfile = readDMLMatrixFromOutputDir("R");
			if(TestUtils.compareMatrices(dmlfile, rfile, eps, "Stat-DML", "Stat-R"))
				return countFlops(output);
			else {
				// other kernels are allowed to fail
				TestUtils.clearAssertionInformation();
				return Long.MAX_VALUE;
			}
		}
		catch(Exception | AssertionError e) {
			// other kernels are allowed to fail
			TestUtils.clearAssertionInformation();
			return Long.MAX_VALUE;
		}
	}

	public static long countFlops(String output) {
		Pattern line = Pattern
			.compile("^-*\\((\\d+)\\)\\s+(\\S+)\\s*(?:[A-Za-z]\\w*\\s+)?(?:\\(([\\d,\\s]+)\\))?.*?\\[(\\d+),(\\d+),");

		HashMap<Integer, long[]> nodes = new HashMap<>(); // id -> {rows, cols, total cost}
		long last = 0;

		for(String s : output.split("\\R")) {
			Matcher m = line.matcher(s.trim());
			if(!m.find())
				continue;

			// id
			int id = Integer.parseInt(m.group(1));
			// operator
			String op = m.group(2);
			// inputs
			int[] in = m.group(3) == null ? new int[0] : Arrays.stream(m.group(3).split(",")).map(String::trim)
				.mapToInt(Integer::parseInt).toArray();

			long cost = 0;
			if(op.equals("ba(+*)") && in.length == 2) {
				long[] a = nodes.get(in[0]), b = nodes.get(in[1]);
				cost = a[0] * a[1] * b[1];
			}
			else if(op.equals("r(r')") && in.length == 1) {
				long[] a = nodes.get(in[0]);
				cost = a[0] * a[1];
			}
			for(int i : in)
				cost += nodes.get(i)[2];

			// rows, cols, total cost
			nodes.put(id, new long[] {Long.parseLong(m.group(4)), Long.parseLong(m.group(5)), cost});
			last = cost;
		}
		// last calc cost is total root cost
		return last;
	}
}
