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

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

import org.apache.sysds.common.Types.DataType;
import org.apache.sysds.common.Types.FileFormat;
import org.apache.sysds.common.Types.ValueType;
import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.controlprogram.caching.MatrixObject;
import org.apache.sysds.runtime.controlprogram.context.ExecutionContext;
import org.apache.sysds.runtime.controlprogram.context.ExecutionContextFactory;
import org.apache.sysds.runtime.data.DenseBlockFP64DEDUP;
import org.apache.sysds.runtime.instructions.cp.UnaryCPInstruction;
import org.apache.sysds.runtime.lineage.LineageCacheEntry;
import org.apache.sysds.runtime.lineage.LineageItem;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.runtime.meta.MatrixCharacteristics;
import org.apache.sysds.runtime.meta.MetaDataFormat;
import org.junit.Assert;
import org.junit.Test;

public class MatrixBlockInPlaceLockTest {

	private static MatrixObject wrap(String name, MatrixBlock mb) {
		MatrixCharacteristics mc = mb != null
			? new MatrixCharacteristics(mb.getNumRows(), mb.getNumColumns(), 1000, mb.getNonZeros())
			: new MatrixCharacteristics(10, 10, 1000, -1);
		return new MatrixObject(ValueType.FP64, name, new MetaDataFormat(mc, FileFormat.BINARY), mb);
	}

	@Test
	public void testInPlaceLockBlocksConcurrentIncRef() throws Exception {
		MatrixBlock mb = new MatrixBlock(10, 10, 1.5);
		Assert.assertEquals(1, mb.incRef());
		Assert.assertTrue(mb.tryAcquireInPlaceLock());
		Assert.assertFalse(mb.tryAcquireInPlaceLock());

		CountDownLatch started = new CountDownLatch(1);
		CountDownLatch completed = new CountDownLatch(1);
		AtomicBoolean observedTwo = new AtomicBoolean(false);
		Thread t = new Thread(() -> {
			started.countDown();
			observedTwo.set(mb.incRef() == 2);
			completed.countDown();
		});
		t.start();
		Assert.assertTrue(started.await(5, TimeUnit.SECONDS));
		Assert.assertFalse(completed.await(50, TimeUnit.MILLISECONDS));

		mb.releaseInPlaceLock();
		Assert.assertTrue(completed.await(5, TimeUnit.SECONDS));
		Assert.assertTrue(observedTwo.get());
		Assert.assertTrue(mb.isShared());
		Assert.assertFalse(mb.tryAcquireInPlaceLock());
	}

	@Test
	public void testTryUpgradeReadToInPlaceBlocksConcurrentReader() {
		MatrixBlock mb = new MatrixBlock(10, 10, 3.7);
		MatrixObject mo = wrap("shared_tmp", mb);

		mo.acquireRead();
		mo.acquireRead();
		Assert.assertFalse(mo.tryUpgradeReadToInPlace());
		mo.release();

		Assert.assertTrue(mo.tryUpgradeReadToInPlace());
		Assert.assertThrows(DMLRuntimeException.class, mo::acquireRead);
		mo.releaseInPlace(false);
		Assert.assertSame(mb, mo.acquireReadAndRelease());
	}

	@Test
	public void testConcurrentUnaryInPlaceAndLineageCachingRace() throws Exception {
		ExecutorService pool = Executors.newFixedThreadPool(2);
		try {
			for(int iter = 0; iter < 100; iter++) {
				ExecutionContext ec = ExecutionContextFactory.createContext();
				MatrixBlock mb = new MatrixBlock(64, 64, 1.7);
				ec.setVariable("A", wrap("race_in_" + iter, mb));
				ec.setVariable("B", wrap("race_out_" + iter, null));
				UnaryCPInstruction inst = UnaryCPInstruction.parseInstruction(
					"CP°round°A·MATRIX·FP64°B·MATRIX·FP64°4°true");

				CountDownLatch start = new CountDownLatch(1);
				LineageCacheEntry entry = new LineageCacheEntry(
					new LineageItem("race_" + iter), DataType.MATRIX, null, null, 1);

				Future<?> writer = pool.submit(() -> {
					await(start);
					inst.processInstruction(ec);
				});
				Future<?> cacher = pool.submit(() -> {
					await(start);
					entry.setValue(mb, 1);
					double first = mb.get(0, 0);
					Assert.assertTrue(Math.abs(first - 1.7) < 1e-9 || Math.abs(first - 2.0) < 1e-9);
					for(int r = 0; r < 64; r++)
						for(int c = 0; c < 64; c++)
							Assert.assertEquals(first, mb.get(r, c), 1e-9);
				});

				start.countDown();
				writer.get(10, TimeUnit.SECONDS);
				cacher.get(10, TimeUnit.SECONDS);
				Assert.assertEquals(2.0, ec.getMatrixObject("B").acquireReadAndRelease().get(0, 0), 1e-9);
			}
		}
		finally {
			pool.shutdownNow();
		}
	}

	@Test
	public void testDedupDenseBlockPreventsInPlace() {
		// Deduplicated dense block must not run in-place
		MatrixBlock mbDedup = new MatrixBlock(4, 2, false, 0, true);
		mbDedup.allocateDenseBlock(true, true);
		DenseBlockFP64DEDUP dedup = (DenseBlockFP64DEDUP) mbDedup.getDenseBlock();
		dedup.setEmbeddingSize(2);
		double[] sharedRow = new double[] {1.7, 2.6};
		for(int r = 0; r < 4; r++)
			dedup.setDedupDirectly(r, sharedRow);
		mbDedup.setNonZeros(8);

		ExecutionContext ec = ExecutionContextFactory.createContext();
		ec.setVariable("G", wrap("dedup_in", mbDedup));
		ec.setVariable("H", wrap("dedup_out", null));
		UnaryCPInstruction.parseInstruction("CP°round°G·MATRIX·FP64°H·MATRIX·FP64°1°true")
			.processInstruction(ec);
		MatrixBlock out = ec.getMatrixObject("H").acquireReadAndRelease();
		Assert.assertNotSame(mbDedup, out);
		Assert.assertEquals(2.0, out.get(0, 0), 1e-9);
		Assert.assertEquals(3.0, out.get(3, 1), 1e-9);
	}

	private static void await(CountDownLatch latch) {
		try {
			latch.await();
		}
		catch(InterruptedException e) {
			Thread.currentThread().interrupt();
			throw new RuntimeException(e);
		}
	}
}
