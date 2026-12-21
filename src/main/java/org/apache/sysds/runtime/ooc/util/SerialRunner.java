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

package org.apache.sysds.runtime.ooc.util;

import java.util.Objects;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Ensures at most one thread executes a {@link Runnable} at a time. Concurrent callers return immediately and cause
 * the active thread to run one additional pass before exiting.
 */
public final class SerialRunner {
	private final Runnable _action;
	private final AtomicInteger _wip = new AtomicInteger();

	public SerialRunner(Runnable action) {
		_action = Objects.requireNonNull(action);
	}

	public void run() {
		if(_wip.getAndIncrement() != 0)
			return;
		int missed = 1;
		try {
			do {
				_action.run();
				missed = _wip.addAndGet(-missed);
			}
			while(missed != 0);
		}
		catch(Throwable error) {
			_wip.set(0);
			throw error;
		}
	}
}
