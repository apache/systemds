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

package org.apache.sysds.runtime.ooc.cache.packed;

import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.util.Arrays;

import org.apache.sysds.runtime.instructions.spark.data.IndexedMatrixValue;
import org.apache.sysds.runtime.ooc.cache.io.SpillableObject;
import org.apache.sysds.runtime.ooc.cache.io.SpillableObjectRegistry;
import org.apache.sysds.runtime.ooc.util.OOCUtils;
import org.apache.sysds.utils.MemoryEstimates;

/** Spillable append-only staging pack of indexed tiles. */
public final class StagingPack implements SpillableObject {
	private IndexedMatrixValue[] _values = new IndexedMatrixValue[8];
	private int _count;
	private long _payloadBytes;

	public void append(IndexedMatrixValue value) {
		append(value, OOCUtils.memoryCharge(value));
	}

	public void append(IndexedMatrixValue value, long bytes) {
		if(_count == _values.length)
			_values = Arrays.copyOf(_values, Math.max(8, _count * 2));
		_values[_count++] = value;
		_payloadBytes += bytes;
	}

	public void appendAll(StagingPack other) {
		for(int i = 0; i < other._count; i++)
			append(other._values[i]);
	}

	public int count() {
		return _count;
	}

	public IndexedMatrixValue value(int index) {
		return _values[index];
	}

	@Override
	public long size() {
		return baseBytes(_values.length) + _payloadBytes;
	}

	@Override
	public void write(DataOutput out) throws IOException {
		out.writeInt(_count);
		for(int i = 0; i < _count; i++)
			SpillableObjectRegistry.write(out, _values[i]);
	}

	@Override
	public void read(DataInput in) throws IOException {
		int count = in.readInt();
		_values = new IndexedMatrixValue[count];
		_count = 0;
		_payloadBytes = 0;
		for(int i = 0; i < count; i++)
			append((IndexedMatrixValue) SpillableObjectRegistry.read(in));
	}

	private static long baseBytes(int capacity) {
		return 56 + (long) MemoryEstimates.objectArrayCost(capacity);
	}
}
