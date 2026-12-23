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

package org.apache.sysds.runtime.ooc.memory;

import java.util.concurrent.CompletableFuture;

/**
 * Memory budget interface for OOC operators and tasks with two reservation levels:
 * <ul>
 * <li><b>Plain reservations</b> ({@code *Reserve*}): acquire broker-backed bytes immediately (e.g., cache pins or
 * continuation work) subject only to broker availability and the consumption limit.</li>
 * <li><b>Task reservations</b> ({@code *ReserveTask*}): admit new operator work, additionally gated by per-operator
 * active-task concurrency and passive-output backpressure.</li>
 * </ul>
 */
public interface MemoryAllowance {
	/** Non-blocking plain reservation; returns {@code false} if broker or consumption limit cannot admit it. */
	boolean tryReserve(long bytes);

	/** Non-blocking task admission. */
	default boolean tryReserveTask(long bytes) {
		return tryReserve(bytes);
	}

	/** Blocks until a plain reservation of {@code bytes} is granted. */
	void reserveBlocking(long bytes);

	CompletableFuture<Void> reserveAsync(long bytes);

	default CompletableFuture<Void> reserveTaskAsync(long bytes) {
		return reserveAsync(bytes);
	}

	/** Asynchronously reserves {@code bytes} in a {@link ReservationBudget}. */
	default CompletableFuture<ReservationBudget> reserveBudgetAsync(long bytes) {
		return reserveAsync(bytes).thenApply(ignored -> new ReservationBudget(this, bytes));
	}

	/** Asynchronously admits a task of {@code bytes} in a {@link ReservationBudget}. */
	default CompletableFuture<ReservationBudget> reserveTaskBudgetAsync(long bytes) {
		return reserveTaskAsync(bytes).thenApply(ignored -> new ReservationBudget(this, bytes));
	}

	void release(long bytes);

	long getUsedMemory();

	/** Marks already-reserved bytes as passive (finished task output awaiting downstream consumption). */
	default void addPassiveMemory(long bytes) {
	}

	default void removePassiveMemory(long bytes) {
	}

	default long getPassiveMemory() {
		return 0;
	}

	default void addParkedMemory(long bytes) {
		addPassiveMemory(bytes);
	}

	default void removeParkedMemory(long bytes) {
		removePassiveMemory(bytes);
	}

	default long getActiveMemory() {
		return Math.max(0, getUsedMemory() - getPassiveMemory());
	}

	void shutdown();

	boolean isShutdown();

	default long getConsumptionLimit() {
		return Long.MAX_VALUE;
	}

	default GlobalMemoryBroker getBroker() {
		return null;
	}

	default MemoryAllowance rootAllowance() {
		return this;
	}

	default String debugState() {
		return getClass().getSimpleName();
	}
}
