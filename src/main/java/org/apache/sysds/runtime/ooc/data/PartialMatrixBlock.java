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

package org.apache.sysds.runtime.ooc.data;

import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.runtime.ooc.cache.io.SpillableObject;
import org.apache.sysds.runtime.ooc.cache.io.SpillableObjectRegistry;

public final class PartialMatrixBlock implements SpillableObject {
	private MatrixBlock _block;
	private int _count;

	public PartialMatrixBlock() {
	}

	public PartialMatrixBlock(MatrixBlock block, int count) {
		_block = block;
		_count = count;
	}

	public MatrixBlock block() {
		return _block;
	}

	public void setBlock(MatrixBlock block) {
		_block = block;
	}

	public int count() {
		return _count;
	}

	@Override
	public long size() {
		if(_block == null)
			return 32L;
		// Charge max(serialized, in-memory) plus 32 B wrapper overhead (object header + ref + int + padding)
		return Math.addExact(Math.max(_block.getExactSerializedSize(), _block.getInMemorySize()), 32);
	}

	@Override
	public void write(DataOutput out) throws IOException {
		out.writeInt(_count);
		SpillableObjectRegistry.writeMatrixBlock(out, _block);
	}

	@Override
	public void read(DataInput in) throws IOException {
		_count = in.readInt();
		_block = SpillableObjectRegistry.readMatrixBlock(in);
	}
}
