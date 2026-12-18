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
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Pattern;

import org.apache.sysds.common.Types;
import org.apache.sysds.common.Types.DataType;
import org.apache.sysds.common.Types.FileFormat;
import org.apache.sysds.common.Types.ValueType;
import org.apache.sysds.hops.OptimizerUtils;
import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.controlprogram.LocalVariableMap;
import org.apache.sysds.runtime.controlprogram.caching.CacheableData;
import org.apache.sysds.runtime.controlprogram.caching.MatrixObject;
import org.apache.sysds.runtime.controlprogram.context.ExecutionContext;
import org.apache.sysds.runtime.controlprogram.context.ExecutionContextFactory;
import org.apache.sysds.runtime.data.DenseBlockFP64DEDUP;
import org.apache.sysds.runtime.data.SparseRowScalar;
import org.apache.sysds.runtime.instructions.cp.ListObject;
import org.apache.sysds.runtime.instructions.cp.UnaryCPInstruction;
import org.apache.sysds.runtime.instructions.cp.UnaryFrameCPInstruction;
import org.apache.sysds.runtime.instructions.cp.UnaryScalarCPInstruction;
import org.apache.sysds.runtime.instructions.fed.UnaryMatrixFEDInstruction;
import org.apache.sysds.runtime.lineage.LineageCache;
import org.apache.sysds.runtime.lineage.LineageCacheEntry;
import org.apache.sysds.runtime.lineage.LineageCacheStatistics;
import org.apache.sysds.runtime.lineage.LineageItem;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.runtime.matrix.data.MatrixValue;
import org.apache.sysds.runtime.matrix.operators.UnaryOperator;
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
	private final static String TEST_NAME_PARFOR = "UnaryUpdateInplaceParfor";
	private final static String TEST_NAME_ISSUE = "UnaryUpdateInplaceIssueExample";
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
		addTestConfiguration(TEST_NAME_PARFOR,
			new TestConfiguration(TEST_CLASS_DIR, TEST_NAME_PARFOR, new String[]{"Out"}));
		addTestConfiguration(TEST_NAME_ISSUE,
			new TestConfiguration(TEST_CLASS_DIR, TEST_NAME_ISSUE, new String[]{"Out"}));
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

	@Test
	public void testInPlaceLockBlocksConcurrentIncRef() throws Exception {
		MatrixBlock mb = new MatrixBlock(10, 10, 1.5);
		Assert.assertEquals(1, mb.incRef());
		Assert.assertTrue("Single ref must acquire in-place lock", mb.tryAcquireInPlaceLock());
		Assert.assertFalse("Second in-place lock must fail while held", mb.tryAcquireInPlaceLock());

		CountDownLatch started = new CountDownLatch(1);
		CountDownLatch completed = new CountDownLatch(1);
		AtomicBoolean acquiredAfterUnlock = new AtomicBoolean(false);
		Thread t = new Thread(() -> {
			started.countDown();
			int refs = mb.incRef();
			acquiredAfterUnlock.set(refs == 2);
			completed.countDown();
		});
		t.start();
		Assert.assertTrue(started.await(5, TimeUnit.SECONDS));
		// incRef must block while in-place lock is held
		Assert.assertFalse(completed.await(50, TimeUnit.MILLISECONDS));

		mb.releaseInPlaceLock();
		Assert.assertTrue(completed.await(5, TimeUnit.SECONDS));
		Assert.assertTrue("incRef should observe refCount=2 after unlock", acquiredAfterUnlock.get());
		Assert.assertFalse("Shared refCount=2 must not acquire in-place lock", mb.tryAcquireInPlaceLock());
		mb.decRef();
		mb.decRef();
		Assert.assertEquals(0, mb.getRefCount());
	}

	@Test
	public void testTryUpgradeReadToInPlaceBlocksConcurrentReader() {
		MatrixBlock mb = new MatrixBlock(10, 10, 3.7);
		MatrixObject mo = new MatrixObject(ValueType.FP64, "shared_tmp",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY), mb);

		// Case 1: Active concurrent reader prevents upgrade to in-place
		mo.acquireRead();
		mo.acquireRead();
		Assert.assertFalse("Upgrade must fail when another reader holds acquireRead",
			mo.tryUpgradeReadToInPlace());
		Assert.assertEquals(1, mb.getRefCount());
		mo.release();

		// Case 2: Sole reader upgrades atomically to MODIFY + in-place lock
		Assert.assertTrue("Sole reader must upgrade to in-place", mo.tryUpgradeReadToInPlace());
		try {
			mo.acquireRead();
			Assert.fail("Concurrent acquireRead must be rejected while in-place MODIFY lock is held");
		}
		catch(DMLRuntimeException expected) {
			// expected
		}
		mo.releaseInPlace(false);
		Assert.assertEquals(1, mb.getRefCount());

		// After release, normal acquireRead works again
		MatrixBlock after = mo.acquireReadAndRelease();
		Assert.assertSame(mb, after);
	}

	@Test
	public void testConcurrentUnaryInPlaceAndLineageCachingRace() throws Exception {
		ExecutorService pool = Executors.newFixedThreadPool(2);
		try {
			for(int iter = 0; iter < 100; iter++) {
				ExecutionContext ec = ExecutionContextFactory.createContext();
				MatrixBlock mb = new MatrixBlock(64, 64, 1.7);
				MatrixObject moIn = new MatrixObject(ValueType.FP64, "race_in_" + iter,
					new MetaDataFormat(new MatrixCharacteristics(64, 64, 1000, 4096), FileFormat.BINARY), mb);
				MatrixObject moOut = new MatrixObject(ValueType.FP64, "race_out_" + iter,
					new MetaDataFormat(new MatrixCharacteristics(64, 64, 1000, 4096), FileFormat.BINARY));
				ec.setVariable("A", moIn);
				ec.setVariable("B", moOut);
				UnaryCPInstruction inst = UnaryCPInstruction.parseInstruction(
					"CP°round°A·MATRIX·FP64°B·MATRIX·FP64°4°true");

				CountDownLatch start = new CountDownLatch(1);
				LineageCacheEntry entry = new LineageCacheEntry(
					new LineageItem("race_" + iter), DataType.MATRIX, null, null, 1);

				Future<?> writer = pool.submit(() -> {
					try {
						start.await();
						inst.processInstruction(ec);
					}
					catch(InterruptedException e) {
						Thread.currentThread().interrupt();
						throw new RuntimeException(e);
					}
				});

				Future<?> cacher = pool.submit(() -> {
					try {
						start.await();
						entry.setValue(mb, 1);
						// Every cell must be uniformly either pre-op (1.7) or post-op (2.0), never torn
						double first = mb.get(0, 0);
						Assert.assertTrue("Unexpected cell value: " + first,
							Math.abs(first - 1.7) < 1e-9 || Math.abs(first - 2.0) < 1e-9);
						for(int r = 0; r < 64; r++) {
							for(int c = 0; c < 64; c++) {
								Assert.assertEquals("Detected torn/mixed in-place mutation",
									first, mb.get(r, c), 1e-9);
							}
						}
					}
					catch(InterruptedException e) {
						Thread.currentThread().interrupt();
						throw new RuntimeException(e);
					}
				});

				start.countDown();
				writer.get(10, TimeUnit.SECONDS);
				cacher.get(10, TimeUnit.SECONDS);

				MatrixBlock out = ec.getMatrixObject("B").acquireReadAndRelease();
				Assert.assertEquals(2.0, out.get(0, 0), 1e-9);
				Assert.assertEquals(2.0, out.get(63, 63), 1e-9);
			}
		}
		finally {
			pool.shutdownNow();
		}
	}

	@Test
	public void testMultiThreadedUnaryInPlaceDenseAndSparse() {
		ExecutionContext ec = ExecutionContextFactory.createContext();

		// Large dense block exceeding PAR_NUMCELL_THRESHOLD2 (256x256 = 65536 > 10000) with k=4 threads
		MatrixBlock dense = new MatrixBlock(256, 256, 1.7);
		MatrixObject moDenseIn = new MatrixObject(ValueType.FP64, "dense_in",
			new MetaDataFormat(new MatrixCharacteristics(256, 256, 1000, 65536), FileFormat.BINARY), dense);
		MatrixObject moDenseOut = new MatrixObject(ValueType.FP64, "dense_out",
			new MetaDataFormat(new MatrixCharacteristics(256, 256, 1000, 65536), FileFormat.BINARY));
		ec.setVariable("D1", moDenseIn);
		ec.setVariable("D2", moDenseOut);
		UnaryCPInstruction instDense = UnaryCPInstruction.parseInstruction(
			"CP°round°D1·MATRIX·FP64°D2·MATRIX·FP64°4°true");
		instDense.processInstruction(ec);
		MatrixBlock denseOut = ec.getMatrixObject("D2").acquireReadAndRelease();
		Assert.assertSame("Expected multi-threaded dense in-place reuse", dense, denseOut);
		Assert.assertEquals(65536, denseOut.getNonZeros());
		Assert.assertEquals(2.0, denseOut.get(0, 0), 1e-9);
		Assert.assertEquals(2.0, denseOut.get(255, 255), 1e-9);
		Assert.assertEquals(1, denseOut.getRefCount());

		// Sparse block with sparse-safe unary op (round maps 0.3 -> 0 and 1.7 -> 2)
		MatrixBlock sparse = new MatrixBlock(50, 50, true);
		sparse.set(0, 1, 0.3);
		sparse.set(10, 20, 1.7);
		sparse.set(49, 49, -2.6);
		Assert.assertTrue(sparse.isInSparseFormat());
		MatrixObject moSparseIn = new MatrixObject(ValueType.FP64, "sparse_in",
			new MetaDataFormat(new MatrixCharacteristics(50, 50, 1000, 3), FileFormat.BINARY), sparse);
		MatrixObject moSparseOut = new MatrixObject(ValueType.FP64, "sparse_out",
			new MetaDataFormat(new MatrixCharacteristics(50, 50, 1000, 3), FileFormat.BINARY));
		ec.setVariable("S1", moSparseIn);
		ec.setVariable("S2", moSparseOut);
		UnaryCPInstruction instSparse = UnaryCPInstruction.parseInstruction(
			"CP°round°S1·MATRIX·FP64°S2·MATRIX·FP64°4°true");
		instSparse.processInstruction(ec);
		MatrixBlock sparseOut = ec.getMatrixObject("S2").acquireReadAndRelease();
		Assert.assertSame("Expected sparse-safe unary in-place reuse", sparse, sparseOut);
		Assert.assertEquals(2, sparseOut.getNonZeros());
		Assert.assertEquals(0.0, sparseOut.get(0, 1), 1e-9);
		Assert.assertEquals(2.0, sparseOut.get(10, 20), 1e-9);
		Assert.assertEquals(-3.0, sparseOut.get(49, 49), 1e-9);
		Assert.assertEquals(1, sparseOut.getRefCount());
	}

	@Test
	public void testParforSharedInputUnaryInPlace() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_PARFOR, false);
	}

	@Test
	public void testParforSharedInputUnaryInPlaceWithLineage() {
		runInPlaceTest(Types.ExecType.CP, TEST_NAME_PARFOR, true);
	}

	@Test
	public void testLineageCacheReusesInPlaceUnaryResult() {
		Types.ExecMode platformOld = setExecMode(Types.ExecType.CP);
		boolean oldFlag = OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE;
		try {
			loadTestConfiguration(getTestConfiguration(TEST_NAME_COLLISION));
			String HOME = SCRIPT_DIR + TEST_DIR;
			fullDMLScriptName = HOME + TEST_NAME_COLLISION + ".dml";
			programArgs = new String[]{"-stats", "-lineage", "reuse_full", "-nvargs", "Out=" + output("Out")};

			LineageCache.resetCache();
			LineageCacheStatistics.reset();
			OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE = true;
			runTest(true, false, null, -1);
			long hitsInPlace = LineageCacheStatistics.getInstHits();
			HashMap<MatrixValue.CellIndex, Double> outInPlace = readDMLMatrixFromOutputDir("Out");

			LineageCache.resetCache();
			LineageCacheStatistics.reset();
			OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE = false;
			runTest(true, false, null, -1);
			HashMap<MatrixValue.CellIndex, Double> outOutOfPlace = readDMLMatrixFromOutputDir("Out");

			TestUtils.compareMatrices(outInPlace, outOutOfPlace, eps, "InPlace", "OutOfPlace");
			Assert.assertTrue("Expected lineage instruction reuse hits with in-place unary enabled",
				hitsInPlace > 0);
		}
		finally {
			rtplatform = platformOld;
			OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE = oldFlag;
		}
	}

	@Test
	public void testCopyShallowPreventsInPlaceMutation() {
		ExecutionContext ec = ExecutionContextFactory.createContext();
		MatrixBlock mb1 = new MatrixBlock(10, 10, 1.7);
		MatrixBlock mb2 = new MatrixBlock().copyShallow(mb1);
		Assert.assertTrue(mb1.isShared());
		Assert.assertTrue(mb2.isShared());

		MatrixObject mo1 = new MatrixObject(ValueType.FP64, "shallow_1",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY), mb1);
		MatrixObject mo2 = new MatrixObject(ValueType.FP64, "shallow_2",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY), mb2);
		MatrixObject moOut = new MatrixObject(ValueType.FP64, "shallow_out",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY));
		ec.setVariable("A", mo1);
		ec.setVariable("B", moOut);
		ec.setVariable("C", mo2);

		UnaryCPInstruction inst = UnaryCPInstruction.parseInstruction(
			"CP°round°A·MATRIX·FP64°B·MATRIX·FP64°1°true");
		inst.processInstruction(ec);
		MatrixBlock out = ec.getMatrixObject("B").acquireReadAndRelease();

		Assert.assertNotSame("copyShallow block must not be mutated in-place", mb1, out);
		Assert.assertEquals(1.7, mb1.get(0, 0), 1e-9);
		Assert.assertEquals(1.7, mb2.get(0, 0), 1e-9);
		Assert.assertEquals(2.0, out.get(0, 0), 1e-9);
	}

	@Test
	public void testSharedBlockStaysLockedWithActiveCaching() throws Exception {
		boolean wasActive = CacheableData.isCachingActive();
		if(!wasActive)
			CacheableData.initCaching();
		try {
			ExecutionContext ec = ExecutionContextFactory.createContext();
			// 100x100 dense = 80 KB > caching threshold, so release() detaches the block
			// and keeps it only via soft reference and buffer pool (both untracked holders)
			MatrixCharacteristics mc = new MatrixCharacteristics(100, 100, 1000, 10000);

			// Positive control: a single-owner block restored from the cache is still updated in-place
			MatrixBlock own = new MatrixBlock(100, 100, 1.7);
			MatrixObject moOwn = new MatrixObject(ValueType.FP64, "cache_own",
				new MetaDataFormat(mc, FileFormat.BINARY), own);
			Assert.assertEquals("release must detach the block from the MatrixObject", 0, own.getRefCount());
			ec.setVariable("O1", moOwn);
			ec.setVariable("O2", new MatrixObject(ValueType.FP64, "cache_own_out",
				new MetaDataFormat(new MatrixCharacteristics(mc), FileFormat.BINARY)));
			UnaryCPInstruction.parseInstruction("CP°round°O1·MATRIX·FP64°O2·MATRIX·FP64°2°true")
				.processInstruction(ec);
			Assert.assertSame("single-owner block must be updated in-place", own,
				ec.getMatrixObject("O2").acquireReadAndRelease());

			// Shared block: two MatrixObjects hold it (e.g., via lineage reuse), both release it
			MatrixBlock mb = new MatrixBlock(100, 100, 1.7);
			MatrixObject mo1 = new MatrixObject(ValueType.FP64, "cache_1", new MetaDataFormat(new MatrixCharacteristics(mc), FileFormat.BINARY));
			MatrixObject mo2 = new MatrixObject(ValueType.FP64, "cache_2", new MetaDataFormat(new MatrixCharacteristics(mc), FileFormat.BINARY));
			mo1.acquireModify(mb);
			mo2.acquireModify(mb);
			mo1.release();
			mo2.release();
			Assert.assertEquals(0, mb.getRefCount());
			Assert.assertTrue(mb.isShared());

			ec.setVariable("M1", mo1);
			ec.setVariable("M2", mo2);
			ec.setVariable("OUT", new MatrixObject(ValueType.FP64, "cache_out",
				new MetaDataFormat(new MatrixCharacteristics(mc), FileFormat.BINARY)));
			UnaryCPInstruction.parseInstruction("CP°round°M2·MATRIX·FP64°OUT·MATRIX·FP64°2°true")
				.processInstruction(ec);

			MatrixBlock out = ec.getMatrixObject("OUT").acquireReadAndRelease();
			Assert.assertNotSame("once-shared block must not be updated in-place", mb, out);
			Assert.assertEquals(2.0, out.get(0, 0), 1e-9);
			Assert.assertEquals(1.7, ec.getMatrixObject("M1").acquireReadAndRelease().get(0, 0), 1e-9);
			Assert.assertEquals(1.7, ec.getMatrixObject("M2").acquireReadAndRelease().get(0, 0), 1e-9);
		}
		finally {
			if(!wasActive)
				CacheableData.disableCaching();
		}
	}

	@Test
	public void testBlockStaysLockedAfterLineageEviction() {
		ExecutionContext ec = ExecutionContextFactory.createContext();
		MatrixBlock mb = new MatrixBlock(10, 10, 1.7);
		MatrixObject mo = new MatrixObject(ValueType.FP64, "evict_in",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY), mb);
		LineageCacheEntry entry = new LineageCacheEntry(
			new LineageItem("evict"), DataType.MATRIX, mb, null, 1);
		Assert.assertEquals(2, mb.getRefCount());
		// simulate eviction from the lineage cache
		entry.setValue((MatrixBlock) null, 1);
		Assert.assertEquals(1, mb.getRefCount());
		Assert.assertTrue(mb.isShared());

		ec.setVariable("A", mo);
		ec.setVariable("B", new MatrixObject(ValueType.FP64, "evict_out",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY)));
		UnaryCPInstruction.parseInstruction("CP°round°A·MATRIX·FP64°B·MATRIX·FP64°1°true")
			.processInstruction(ec);

		MatrixBlock out = ec.getMatrixObject("B").acquireReadAndRelease();
		Assert.assertNotSame("block evicted from lineage cache must stay locked", mb, out);
		Assert.assertEquals(1.7, mb.get(0, 0), 1e-9);
		Assert.assertEquals(2.0, out.get(0, 0), 1e-9);
	}

	@Test
	public void testIssueExampleRoundInPlace() {
		Types.ExecMode platformOld = setExecMode(Types.ExecType.CP);
		boolean oldFlag = OptimizerUtils.ALLOW_UNARY_UPDATE_IN_PLACE;
		try {
			loadTestConfiguration(getTestConfiguration(TEST_NAME_ISSUE));
			fullDMLScriptName = SCRIPT_DIR + TEST_DIR + TEST_NAME_ISSUE + ".dml";
			programArgs = new String[]{"-explain", "-nvargs", "Out=" + output("Out")};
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

	@Test
	public void testEmptyDenseAndSparseRowScalarInPlace() {
		ExecutionContext ec = ExecutionContextFactory.createContext();

		// Empty dense block + sparse-safe op must stay unallocated in-place
		MatrixBlock emptyDense = new MatrixBlock(100, 100, false);
		Assert.assertNull(emptyDense.getDenseBlock());
		MatrixObject moEmpty = new MatrixObject(ValueType.FP64, "empty_in",
			new MetaDataFormat(new MatrixCharacteristics(100, 100, 1000, 0), FileFormat.BINARY), emptyDense);
		MatrixObject moEmptyOut = new MatrixObject(ValueType.FP64, "empty_out",
			new MetaDataFormat(new MatrixCharacteristics(100, 100, 1000, 0), FileFormat.BINARY));
		ec.setVariable("E1", moEmpty);
		ec.setVariable("E2", moEmptyOut);
		UnaryCPInstruction instEmpty = UnaryCPInstruction.parseInstruction(
			"CP°round°E1·MATRIX·FP64°E2·MATRIX·FP64°2°true");
		instEmpty.processInstruction(ec);
		MatrixBlock emptyOut = ec.getMatrixObject("E2").acquireReadAndRelease();
		Assert.assertSame(emptyDense, emptyOut);
		Assert.assertNull("Sparse-safe op on empty dense block must not allocate dense array",
			emptyOut.getDenseBlock());
		Assert.assertEquals(0, emptyOut.getNonZeros());

		// SparseRowScalar rows (single non-zero per row) updated in-place without SparseRowVector allocation
		MatrixBlock sparse = new MatrixBlock(50, 50, true);
		sparse.allocateSparseRowsBlock();
		sparse.getSparseBlock().set(0, new SparseRowScalar(5, 0.3), false);  // rounds to 0
		sparse.getSparseBlock().set(10, new SparseRowScalar(7, 1.7), false); // rounds to 2
		sparse.setNonZeros(2);
		Assert.assertTrue(sparse.getSparseBlock().get(0) instanceof SparseRowScalar);
		Assert.assertTrue(sparse.getSparseBlock().get(10) instanceof SparseRowScalar);
		MatrixObject moSp = new MatrixObject(ValueType.FP64, "sp_scalar_in",
			new MetaDataFormat(new MatrixCharacteristics(50, 50, 1000, 2), FileFormat.BINARY), sparse);
		MatrixObject moSpOut = new MatrixObject(ValueType.FP64, "sp_scalar_out",
			new MetaDataFormat(new MatrixCharacteristics(50, 50, 1000, 2), FileFormat.BINARY));
		ec.setVariable("SP1", moSp);
		ec.setVariable("SP2", moSpOut);
		UnaryCPInstruction instSp = UnaryCPInstruction.parseInstruction(
			"CP°round°SP1·MATRIX·FP64°SP2·MATRIX·FP64°1°true");
		instSp.processInstruction(ec);
		MatrixBlock spOut = ec.getMatrixObject("SP2").acquireReadAndRelease();
		Assert.assertSame(sparse, spOut);
		Assert.assertEquals(1, spOut.getNonZeros());
		Assert.assertEquals(0.0, spOut.get(0, 5), 1e-9);
		Assert.assertEquals(2.0, spOut.get(10, 7), 1e-9);
		Assert.assertTrue(spOut.getSparseBlock().get(10) instanceof SparseRowScalar);
	}

	@Test
	public void testNestedListAliasAndClonedVarMap() {
		ExecutionContext ec = ExecutionContextFactory.createContext();

		// Nested ListObject (list(list(mo))) must prevent in-place mutation
		MatrixBlock mb1 = new MatrixBlock(10, 10, 2.6);
		MatrixObject mo1 = new MatrixObject(ValueType.FP64, "nested_in",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY), mb1);
		ec.setVariable("N1", mo1);
		ec.setVariable("N2", new MatrixObject(ValueType.FP64, "nested_out",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY)));
		ec.setVariable("NL", new ListObject(new ListObject[] {new ListObject(new MatrixObject[] {mo1})}));
		UnaryCPInstruction.parseInstruction("CP°round°N1·MATRIX·FP64°N2·MATRIX·FP64°1°true")
			.processInstruction(ec);
		MatrixBlock out1 = ec.getMatrixObject("N2").acquireReadAndRelease();
		Assert.assertNotSame("Nested ListObject alias must prevent in-place mutation", mb1, out1);
		Assert.assertEquals(2.6, mb1.get(0, 0), 1e-9);
		Assert.assertEquals(3.0, out1.get(0, 0), 1e-9);

		// A discarded LocalVariableMap clone must NOT block subsequent in-place updates
		MatrixBlock mb2 = new MatrixBlock(10, 10, 1.7);
		MatrixObject mo2 = new MatrixObject(ValueType.FP64, "clone_in",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY), mb2);
		ec.setVariable("C1", mo2);
		ec.setVariable("C2", new MatrixObject(ValueType.FP64, "clone_out",
			new MetaDataFormat(new MatrixCharacteristics(10, 10, 1000, 100), FileFormat.BINARY)));
		LocalVariableMap temporaryClone = new LocalVariableMap(ec.getVariables());
		Assert.assertNotNull(temporaryClone);
		UnaryCPInstruction.parseInstruction("CP°round°C1·MATRIX·FP64°C2·MATRIX·FP64°1°true")
			.processInstruction(ec);
		MatrixBlock out2 = ec.getMatrixObject("C2").acquireReadAndRelease();
		Assert.assertSame("Temporary LocalVariableMap clone must not leak and block in-place", mb2, out2);
		Assert.assertEquals(2.0, out2.get(0, 0), 1e-9);
	}

	@Test
	public void testDenseToEmptyInPlaceWithActiveCaching() throws Exception {
		boolean wasActive = CacheableData.isCachingActive();
		if(!wasActive)
			CacheableData.initCaching();
		try {
			ExecutionContext ec = ExecutionContextFactory.createContext();
			MatrixCharacteristics mc = new MatrixCharacteristics(100, 100, 1000, 10000);
			// 100x100 dense (> 4 KB caching threshold) filled with 0.3 -> rounds to all zeros
			MatrixBlock mb = new MatrixBlock(100, 100, 0.3);
			MatrixObject moIn = new MatrixObject(ValueType.FP64, "zero_in",
				new MetaDataFormat(mc, FileFormat.BINARY), mb);
			MatrixObject moOut = new MatrixObject(ValueType.FP64, "zero_out",
				new MetaDataFormat(new MatrixCharacteristics(mc), FileFormat.BINARY));
			ec.setVariable("Z1", moIn);
			ec.setVariable("Z2", moOut);

			UnaryCPInstruction.parseInstruction("CP°round°Z1·MATRIX·FP64°Z2·MATRIX·FP64°2°true")
				.processInstruction(ec);
			MatrixBlock out = ec.getMatrixObject("Z2").acquireReadAndRelease();
			Assert.assertSame("Dense-to-empty in-place should reuse MatrixBlock", mb, out);
			Assert.assertEquals(0, out.getNonZeros());
			Assert.assertTrue("Empty result should compact to sparse representation", out.isInSparseFormat());
			Assert.assertEquals(1, out.getRefCount());
		}
		finally {
			if(!wasActive)
				CacheableData.disableCaching();
		}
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
