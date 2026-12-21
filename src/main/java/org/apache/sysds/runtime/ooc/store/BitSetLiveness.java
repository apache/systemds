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

package org.apache.sysds.runtime.ooc.store;

import java.util.BitSet;

public final class BitSetLiveness implements MaterializedStore.Liveness {
	private final BitSet _consumed;
	private volatile boolean _open = true;

	public BitSetLiveness() {
		this(true);
	}

	private BitSetLiveness(boolean trackConsumed) {
		_consumed = trackConsumed ? new BitSet() : null;
	}

	public static BitSetLiveness retained() {
		return new BitSetLiveness(false);
	}

	@Override
	public void release() {
		_open = false;
	}

	@Override
	public boolean needs(int index) {
		if(!_open || index < 0)
			return false;
		if(_consumed == null)
			return true;
		synchronized(_consumed) {
			return !_consumed.get(index);
		}
	}

	@Override
	public void consumed(int index) {
		if(_consumed == null)
			return;
		synchronized(_consumed) {
			_consumed.set(index);
		}
	}
}
