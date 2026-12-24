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

package org.apache.sysds.test.component.ooc.memory;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

import org.apache.sysds.conf.ConfigurationManager;
import org.apache.sysds.conf.DMLConfig;
import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.instructions.ooc.OOCStream;
import org.apache.sysds.runtime.instructions.ooc.SubscribableTaskQueue;
import org.apache.sysds.runtime.ooc.memory.GlobalMemoryBroker;
import org.apache.sysds.runtime.ooc.memory.ReservationBudget;
import org.apache.sysds.runtime.ooc.memory.SyncMemoryAllowance;
import org.apache.sysds.runtime.ooc.stream.AllocatedOOCStream;
import org.apache.sysds.utils.stats.InfrastructureAnalyzer;
import org.junit.After;
import org.junit.Assert;
import org.junit.Before;
import org.junit.Test;

public class OOCMemoryAllowanceTest {
	private DMLConfig _previousConfig;

	@Before
	public void configureSmallBrokers() {
		_previousConfig = ConfigurationManager.getDMLConfig();
		ConfigurationManager.setLocalConfig(new DMLConfig());
	}

	@After
	public void restoreConfig() {
		ConfigurationManager.setLocalConfig(_previousConfig);
	}

	@Test
	public void testConfiguredStrictThresholds() {
		long mb = 1L << 20;
		for(long capacity : new long[] {1000 * mb, 256 * mb}) {
			GlobalMemoryBroker broker = new GlobalMemoryBroker(capacity);
			SyncMemoryAllowance allowance = new SyncMemoryAllowance(broker);
			long threshold = capacity == 1000 * mb ? 850 * mb : 156 * mb;
			try {
				allowance.reserveBlocking(threshold - mb);
				Assert.assertFalse(broker.isStrictMode());
				allowance.reserveBlocking(mb);
				Assert.assertTrue(broker.isStrictMode());
				allowance.release(threshold);
				Assert.assertFalse(broker.isStrictMode());
			}
			finally {
				allowance.shutdown();
			}
		}
	}

	@Test
	public void testBlockedReservationWakesOnRelease() throws Exception {
		GlobalMemoryBroker broker = smallBroker(100);
		SyncMemoryAllowance holder = new SyncMemoryAllowance(broker);
		SyncMemoryAllowance waiter = new SyncMemoryAllowance(broker);
		try {
			holder.reserveBlocking(100);
			CompletableFuture<Void> reservation = waiter.reserveAsync(50);
			Assert.assertFalse(reservation.isDone());

			holder.release(50);
			reservation.get(10, TimeUnit.SECONDS);
			Assert.assertEquals(50, holder.getUsedMemory());
			Assert.assertEquals(50, waiter.getUsedMemory());
		}
		finally {
			holder.release(holder.getUsedMemory());
			waiter.release(waiter.getUsedMemory());
			holder.shutdown();
			waiter.shutdown();
		}
	}

	@Test
	public void testReservationWaiters() throws Exception {
		GlobalMemoryBroker broker = smallBroker(100);
		SyncMemoryAllowance allowance = new SyncMemoryAllowance(broker);
		try {
			allowance.reserveBlocking(100);
			CompletableFuture<Void> first = allowance.reserveAsync(60);
			Assert.assertFalse(first.isDone());

			allowance.release(20);
			CompletableFuture<Void> second = allowance.reserveAsync(20);
			Assert.assertFalse(second.isDone());

			allowance.release(60);
			first.get(10, TimeUnit.SECONDS);
			second.get(10, TimeUnit.SECONDS);
			Assert.assertEquals(100, allowance.getUsedMemory());
		}
		finally {
			allowance.release(allowance.getUsedMemory());
			allowance.shutdown();
		}
	}

	@Test
	public void testStrictFairShare() throws Exception {
		// Crossing fair share once is allowed, subsequent request is rejected.
		GlobalMemoryBroker broker = smallBroker(100);
		SyncMemoryAllowance allowance = new SyncMemoryAllowance(broker);
		SyncMemoryAllowance peer = new SyncMemoryAllowance(broker);
		try {
			peer.reserveBlocking(41);
			allowance.reserveBlocking(40);
			Assert.assertTrue(broker.isStrictMode());
			Assert.assertEquals(50, broker.getFairShare(15));
			Assert.assertTrue(allowance.tryReserve(15));
			Assert.assertFalse(allowance.tryReserve(1));
		}
		finally {
			allowance.release(allowance.getUsedMemory());
			peer.release(peer.getUsedMemory());
			allowance.shutdown();
			peer.shutdown();
		}

		// Under-share waiter wakes on release even while broker remains in strict mode.
		GlobalMemoryBroker strictBroker = smallBroker(100);
		SyncMemoryAllowance holder = new SyncMemoryAllowance(strictBroker, 85);
		SyncMemoryAllowance waiter = new SyncMemoryAllowance(strictBroker);
		try {
			holder.reserveBlocking(85);
			Assert.assertTrue(strictBroker.isStrictMode());
			CompletableFuture<Void> reservation = waiter.reserveAsync(20);
			Assert.assertFalse(reservation.isDone());

			holder.release(5);
			reservation.get(10, TimeUnit.SECONDS);
			Assert.assertTrue(strictBroker.isStrictMode());
			Assert.assertEquals(20, waiter.getUsedMemory());
		}
		finally {
			holder.release(holder.getUsedMemory());
			waiter.release(waiter.getUsedMemory());
			holder.shutdown();
			waiter.shutdown();
		}
	}

	@Test
	public void testPassiveBudgetAccounting() {
		GlobalMemoryBroker broker = smallBroker(100);
		SyncMemoryAllowance allowance = new SyncMemoryAllowance(broker);
		try {
			allowance.reserveBlocking(100);
			ReservationBudget budget = new ReservationBudget(allowance, 100);
			budget.reserveBlocking(60);
			Assert.assertEquals(100, allowance.getActiveMemory());
			Assert.assertEquals(0, allowance.getPassiveMemory());

			budget.close();
			Assert.assertEquals(0, allowance.getActiveMemory());
			Assert.assertEquals(60, allowance.getPassiveMemory());
			budget.release(20);
			Assert.assertEquals(40, allowance.getPassiveMemory());
			budget.release(40);
			Assert.assertEquals(0, allowance.getPassiveMemory());
			Assert.assertEquals(0, allowance.getUsedMemory());

			allowance.reserveBlocking(100);
			ReservationBudget root = new ReservationBudget(allowance, 100);
			root.reserveBlocking(60);
			ReservationBudget child = new ReservationBudget(root, 60);
			child.reserveBlocking(40);
			child.close();
			Assert.assertEquals(0, allowance.getPassiveMemory());
			root.close();
			Assert.assertEquals(40, allowance.getPassiveMemory());
			child.release(40);
			Assert.assertEquals(0, allowance.getPassiveMemory());
			Assert.assertEquals(0, allowance.getUsedMemory());

			// Out-of-order consumer release before budget.close() nets cleanly to 0.
			allowance.removePassiveMemory(10);
			allowance.addPassiveMemory(10);
			Assert.assertEquals(0, allowance.getPassiveMemory());
		}
		finally {
			if(allowance.getUsedMemory() > 0)
				allowance.release(allowance.getUsedMemory());
			allowance.shutdown();
		}
	}

	@Test
	public void testPassiveTaskAdmission() {
		int parallelism = InfrastructureAnalyzer.getLocalParallelism();
		GlobalMemoryBroker broker = new GlobalMemoryBroker(Math.max(1000, 4L * parallelism));
		SyncMemoryAllowance allowance = new SyncMemoryAllowance(broker);
		List<ReservationBudget> budgets = new ArrayList<>();
		try {
			while(allowance.tryReserveTask(1)) {
				ReservationBudget budget = new ReservationBudget(allowance, 1);
				budget.reserveBlocking(1);
				budgets.add(budget);
			}
			Assert.assertEquals(parallelism + 2, budgets.size());
			for(ReservationBudget budget : budgets)
				budget.close();
			Assert.assertEquals(0, allowance.getActiveMemory());
			Assert.assertEquals(parallelism + 2L, allowance.getPassiveMemory());
			Assert.assertFalse(allowance.tryReserveTask(1));
			for(ReservationBudget budget : budgets)
				budget.release(1);
			Assert.assertEquals(0, allowance.getPassiveMemory());
			Assert.assertTrue(allowance.tryReserveTask(1));
			allowance.release(1);
		}
		finally {
			if(allowance.getUsedMemory() > 0)
				allowance.release(allowance.getUsedMemory());
			allowance.shutdown();
		}
	}

	@Test(timeout = 10000)
	public void testPrefetchLimitIncludesActiveAndParkedBytes() throws Exception {
		for(boolean strict : new boolean[] {false, true}) {
			GlobalMemoryBroker broker = smallBroker(1000);
			SyncMemoryAllowance holder = new SyncMemoryAllowance(broker);
			SyncMemoryAllowance reader = new SyncMemoryAllowance(broker, 80);
			try {
				if(strict)
					holder.reserveBlocking(850);
				reader.reserveBlocking(60);
				reader.addParkedMemory(30);
				reader.release(30);
				Assert.assertEquals(30, reader.getActiveMemory());
				Assert.assertEquals(30, reader.getPassiveMemory());
				Assert.assertFalse(reader.tryReserve(21));
				Assert.assertTrue(reader.tryReserve(20));
				CompletableFuture<Void> waiting = reader.reserveAsync(1);
				Assert.assertFalse(waiting.isDone());
				reader.removeParkedMemory(30);
				waiting.get(5, TimeUnit.SECONDS);
				Assert.assertEquals(51, reader.getUsedMemory());
				Assert.assertEquals(0, reader.getPassiveMemory());
			}
			finally {
				reader.release(reader.getUsedMemory());
				holder.release(holder.getUsedMemory());
				reader.shutdown();
				holder.shutdown();
			}
		}
	}

	@Test
	public void testSplitBudgetSurvivesOriginalBudget() {
		GlobalMemoryBroker broker = smallBroker(1000);
		SyncMemoryAllowance allowance = new SyncMemoryAllowance(broker);
		allowance.reserveBlocking(100);
		try {
			ReservationBudget original = new ReservationBudget(allowance, 100);
			try(ReservationBudget split = original.split(40).enableReuse()) {
				original.close();
				Assert.assertEquals(40, allowance.getUsedMemory());
				Assert.assertFalse(split.isShutdown());
				Assert.assertTrue(split.tryReserve(40));
				split.release(40);
				Assert.assertEquals(40, allowance.getUsedMemory());
			}
			Assert.assertEquals(0, allowance.getUsedMemory());
		}
		finally {
			if(allowance.getUsedMemory() > 0)
				allowance.release(allowance.getUsedMemory());
			allowance.shutdown();
		}
	}

	@Test
	public void testInsufficientBudgetFailsWithoutParentReservation() {
		GlobalMemoryBroker broker = smallBroker(100);
		SyncMemoryAllowance allowance = new SyncMemoryAllowance(broker);
		try {
			allowance.reserveBlocking(20);
			ReservationBudget budget = new ReservationBudget(allowance, 20);
			try {
				budget.reserveBlocking(21);
				Assert.fail("An admitted task must not grow its budget implicitly");
			}
			catch(IllegalStateException expected) {
				Assert.assertTrue(expected.getMessage().contains("20 bytes available"));
			}
			CompletableFuture<Void> rejected = budget.reserveAsync(21);
			Assert.assertTrue(rejected.isDone());
			rejected.whenComplete((ignored, error) ->
				Assert.assertTrue(error instanceof IllegalStateException));
			Assert.assertEquals(20, budget.getGrantedMemory());
			Assert.assertEquals(20, allowance.getUsedMemory());
			budget.close();
			Assert.assertEquals(0, allowance.getUsedMemory());
		}
		finally {
			if(allowance.getUsedMemory() > 0)
				allowance.release(allowance.getUsedMemory());
			allowance.shutdown();
		}
	}

	@Test
	public void testAllocatedStreamReservations() {
		GlobalMemoryBroker broker = smallBroker(100);
		SyncMemoryAllowance allowance = new SyncMemoryAllowance(broker);
		SubscribableTaskQueue<Integer> source = new SubscribableTaskQueue<>();
		AllocatedOOCStream<Integer> allocated = new AllocatedOOCStream<>(source, allowance, value -> 60);
		try {
			allowance.reserveBlocking(100);
			source.enqueue(1);
			Assert.assertEquals(100, allowance.getUsedMemory());

			allowance.release(100);
			OOCStream.QueueCallback<Integer> first = allocated.dequeueCB();
			ReservationBudget budget = AllocatedOOCStream.detachBudget(first);
			Assert.assertNotNull(budget);
			first.close();
			Assert.assertEquals(60, allowance.getUsedMemory());
			budget.reserveBlocking(20);
			budget.release(20);
			Assert.assertEquals(40, allowance.getUsedMemory());
			budget.close();
			Assert.assertEquals(0, allowance.getUsedMemory());

			allowance.reserveBlocking(60);
			ReservationBudget reusable = new ReservationBudget(allowance, 60).enableReuse();
			reusable.reserveBlocking(40);
			reusable.release(40);
			reusable.reserveBlocking(40);
			reusable.release(40);
			reusable.close();
			Assert.assertEquals(0, allowance.getUsedMemory());

			source.enqueue(2);
			OOCStream.QueueCallback<Integer> second = allocated.dequeueCB();
			OOCStream.QueueCallback<Integer> retained = second.keepOpen();
			second.close();
			Assert.assertEquals(60, allowance.getUsedMemory());
			retained.close();
			Assert.assertEquals(0, allowance.getUsedMemory());
			source.closeInput();
			Assert.assertNull(allocated.dequeueCB());
		}
		finally {
			if(allowance.getUsedMemory() > 0)
				allowance.release(allowance.getUsedMemory());
			allowance.shutdown();
		}
	}

	@Test
	public void testAllocatedStreamFailure() {
		GlobalMemoryBroker broker = smallBroker(100);
		SyncMemoryAllowance allowance = new SyncMemoryAllowance(broker);
		SubscribableTaskQueue<Integer> source = new SubscribableTaskQueue<>();
		new AllocatedOOCStream<>(source, allowance, value -> 60);
		try {
			allowance.reserveBlocking(100);
			source.enqueue(1);
			source.propagateFailure(new DMLRuntimeException("injected failure"));
			allowance.release(100);
			Assert.assertEquals(0, allowance.getUsedMemory());
		}
		finally {
			if(allowance.getUsedMemory() > 0)
				allowance.release(allowance.getUsedMemory());
			allowance.shutdown();
		}
	}

	private static GlobalMemoryBroker smallBroker(long allowedBytes) {
		return new GlobalMemoryBroker(allowedBytes, 0, 0.8);
	}
}
