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

import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.instructions.ooc.OOCStream;
import org.apache.sysds.runtime.instructions.ooc.SubscribableTaskQueue;
import org.apache.sysds.runtime.ooc.cache.OOCFuture;
import org.apache.sysds.runtime.ooc.memory.GlobalMemoryBroker;
import org.apache.sysds.runtime.ooc.memory.MemoryAllowance;
import org.apache.sysds.runtime.ooc.memory.MemoryBroker;
import org.apache.sysds.runtime.ooc.memory.ReservationBudget;
import org.apache.sysds.runtime.ooc.memory.SyncMemoryAllowance;
import org.apache.sysds.runtime.ooc.stream.AllocatedOOCStream;
import org.junit.Assert;
import org.junit.Test;

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

public class OOCMemoryAllowanceTest {
	@Test
	public void testBlockedReservationReclaims() throws Exception {
		GlobalMemoryBroker broker = new GlobalMemoryBroker(100);
		SyncMemoryAllowance holder = new SyncMemoryAllowance(broker);
		SyncMemoryAllowance waiter = new SyncMemoryAllowance(broker);
		try {
			holder.reserveBlocking(100);
			OOCFuture<Void> reservation = waiter.reserveAsync(50);
			Assert.assertFalse(reservation.isDone());

			holder.release(50);
			reservation.get(10, TimeUnit.SECONDS);
			Assert.assertEquals(50, holder.getGrantedMemory());
			Assert.assertEquals(50, waiter.getUsedMemory());
		}
		finally {
			holder.release(holder.getUsedMemory());
			waiter.release(waiter.getUsedMemory());
			holder.destroy();
			waiter.destroy();
		}
	}

	@Test
	public void testReservationWaiters() throws Exception {
		CoordinatedBroker broker = new CoordinatedBroker(new GlobalMemoryBroker(100));
		SyncMemoryAllowance allowance = new SyncMemoryAllowance(broker);
		try {
			allowance.reserveBlocking(100);
			OOCFuture<Void> first = allowance.reserveAsync(60);
			Assert.assertFalse(first.isDone());

			allowance.release(20);
			OOCFuture<Void> second = allowance.reserveAsync(20);
			Assert.assertFalse(second.isDone());

			allowance.release(60);
			first.get(10, TimeUnit.SECONDS);
			second.get(10, TimeUnit.SECONDS);
			Assert.assertEquals(100, allowance.getUsedMemory());
		}
		finally {
			allowance.release(allowance.getUsedMemory());
			allowance.destroy();
			broker.destroy();
		}
	}

	@Test
	public void testAllocatedStreamReservations() {
		GlobalMemoryBroker broker = new GlobalMemoryBroker(100);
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
			allowance.destroy();
		}
	}

	@Test
	public void testAllocatedStreamFailure() {
		GlobalMemoryBroker broker = new GlobalMemoryBroker(100);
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
			allowance.destroy();
		}
	}

	static class CoordinatedBroker extends SyncMemoryAllowance implements MemoryBroker {
		private final List<MemoryAllowance> _children;
		private final Map<MemoryAllowance, Long> _credits;
		private record TargetUpdate(MemoryAllowance allowance, long target) {}

		CoordinatedBroker(MemoryBroker parentBroker) {
			super(parentBroker);
			_children = new ArrayList<>();
			_credits = new IdentityHashMap<>();
		}

		@Override
		public void attachAllowance(MemoryAllowance allowance) {
			List<TargetUpdate> updates;
			synchronized(this) {
				_children.add(allowance);
				_credits.put(allowance, 0L);
				updates = rebalanceTargetsLocked();
			}
			applyTargetUpdates(updates);
		}

		@Override
		public void reservationBlocked(MemoryAllowance allowance, long bytes) {
		}

		@Override
		public long requestMemory(MemoryAllowance allowance, long minSize, long maxSize) {
			if(!_credits.containsKey(allowance))
				throw new UnsupportedOperationException("Allowance is not attached to CoordinatedBroker.");
			List<TargetUpdate> updates;
			long granted;
			synchronized(this) {
				granted = requestGrantLocked(allowance, minSize);
				updates = rebalanceTargetsLocked();
			}
			applyTargetUpdates(updates);
			return granted;
		}

		@Override
		public void freeMemory(MemoryAllowance allowance, long freedMemory) {
			if(!_credits.containsKey(allowance))
				throw new UnsupportedOperationException("Allowance is not attached to CoordinatedBroker.");
			if(freedMemory <= 0)
				return;
			List<TargetUpdate> updates;
			synchronized(this) {
				release(freedMemory);
				updates = rebalanceTargetsLocked();
			}
			applyTargetUpdates(updates);
		}

		@Override
		public void shutdownAllowance(MemoryAllowance allowance) {
			if(!_credits.containsKey(allowance))
				throw new UnsupportedOperationException("Allowance is not attached to CoordinatedBroker.");
			List<TargetUpdate> updates;
			synchronized(this) {
				updates = rebalanceTargetsLocked();
			}
			applyTargetUpdates(updates);
		}

		@Override
		public void destroyAllowance(MemoryAllowance allowance, long freedMemory) {
			if(!_credits.containsKey(allowance))
				throw new UnsupportedOperationException("Allowance is not attached to CoordinatedBroker.");
			List<TargetUpdate> updates;
			synchronized(this) {
				_children.remove(allowance);
				_credits.remove(allowance);
				if(freedMemory > 0)
					release(freedMemory);
				updates = rebalanceTargetsLocked();
			}
			applyTargetUpdates(updates);
		}

		private long requestGrantLocked(MemoryAllowance requester, long minSize) {
			int n = _children.size();
			if(n == 0)
				return 0;
			long credit = _credits.getOrDefault(requester, 0L);
			if(credit >= minSize) {
				_credits.put(requester, credit - minSize);
				return minSize;
			}

			long granted = credit;
			long missing = minSize - granted;
			long total = n * missing;
			if(!tryReserve(total))
				return 0;
			_credits.put(requester, 0L);
			for(MemoryAllowance child : _children) {
				if(child == requester)
					continue;
				_credits.put(child, _credits.getOrDefault(child, 0L) + missing);
			}
			return minSize;
		}

		private List<TargetUpdate> rebalanceTargetsLocked() {
			List<TargetUpdate> updates = new ArrayList<>(_children.size());
			long target = getTargetMemory();
			int n = _children.size();
			long share = n == 0 ? 0 : target / n;
			for(MemoryAllowance child : _children)
				updates.add(new TargetUpdate(child, share));
			return updates;
		}

		private static void applyTargetUpdates(List<TargetUpdate> updates) {
			for(TargetUpdate update : updates)
				update.allowance.setTargetMemory(update.target);
		}
	}
}
