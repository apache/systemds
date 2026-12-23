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

import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.runtime.ooc.cache.io.SpillableObject;
import org.apache.sysds.runtime.ooc.cache.io.SpillableObjectRegistry;
import org.apache.sysds.runtime.ooc.util.OOCUtils;
import org.apache.sysds.utils.MemoryEstimates;

public final class ReblockStagingPack implements SpillableObject {
	public MatrixBlock[] fragments;
	public int[] counts;
	private long _bytes;

	public ReblockStagingPack() {
	}

	public ReblockStagingPack(int groups, int fanIn) {
		init(groups, fanIn);
	}

	public void insert(int group, int slot, MatrixBlock block) {
		if(fragments[slot] != null)
			throw new IllegalStateException("Duplicate reblock fragment");
		fragments[slot] = block;
		counts[group]++;
		_bytes += OOCUtils.memoryCharge(block);
	}

	public void mergeFrom(ReblockStagingPack other) {
		int fanIn = fragments.length / counts.length;
		for(int slot = 0; slot < other.fragments.length; slot++)
			if(other.fragments[slot] != null)
				insert(slot / fanIn, slot, other.fragments[slot]);
	}

	public void removeGroup(int group, int fanIn) {
		for(int slot = group * fanIn; slot < (group + 1) * fanIn; slot++) {
			MatrixBlock block = fragments[slot];
			if(block != null) {
				_bytes -= OOCUtils.memoryCharge(block);
				fragments[slot] = null;
			}
		}
		counts[group] = 0;
	}

	public boolean isEmpty() {
		for(int count : counts)
			if(count != 0)
				return false;
		return true;
	}

	@Override
	public long size() {
		return _bytes;
	}

	@Override
	public void write(DataOutput out) throws IOException {
		out.writeInt(counts.length);
		out.writeInt(fragments.length / counts.length);
		int records = 0;
		for(int count : counts)
			records += count;
		out.writeInt(records);
		for(int slot = 0; slot < fragments.length; slot++)
			if(fragments[slot] != null) {
				out.writeInt(slot);
				SpillableObjectRegistry.writeMatrixBlock(out, fragments[slot]);
			}
	}

	@Override
	public void read(DataInput in) throws IOException {
		int groups = in.readInt();
		int fanIn = in.readInt();
		init(groups, fanIn);
		int records = in.readInt();
		for(int i = 0; i < records; i++) {
			int slot = in.readInt();
			insert(slot / fanIn, slot, SpillableObjectRegistry.readMatrixBlock(in));
		}
	}

	private void init(int groups, int fanIn) {
		fragments = new MatrixBlock[groups * fanIn];
		counts = new int[groups];
		_bytes = 48L + (long) MemoryEstimates.objectArrayCost(fragments.length)
			+ (long) MemoryEstimates.intArrayCost(counts.length);
	}
}
