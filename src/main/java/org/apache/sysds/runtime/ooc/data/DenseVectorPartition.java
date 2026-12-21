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

import org.apache.sysds.runtime.matrix.data.LibMatrixMult;
import org.apache.sysds.runtime.matrix.data.MatrixBlockDataInput;
import org.apache.sysds.runtime.matrix.data.MatrixBlockDataOutput;
import org.apache.sysds.runtime.ooc.cache.io.SpillableObject;
import org.apache.sysds.utils.MemoryEstimates;

public final class DenseVectorPartition implements SpillableObject {
	private double[] _values;

	public DenseVectorPartition() {
	}

	public DenseVectorPartition(int length) {
		_values = new double[length];
	}

	public double[] values() {
		return _values;
	}

	public int length() {
		return _values.length;
	}

	public void addFrom(DenseVectorPartition other) {
		LibMatrixMult.vectAdd(other._values, _values, 0, 0, _values.length);
	}

	@Override
	public long size() {
		return 48L + (long) MemoryEstimates.doubleArrayCost(_values.length);
	}

	@Override
	public void write(DataOutput out) throws IOException {
		double[] values = _values;
		out.writeInt(values.length);
		if(values.length > 0) {
			if(out instanceof MatrixBlockDataOutput mbout)
				mbout.writeDoubleArray(values.length, values);
			else {
				for(int i = 0; i < values.length; i++)
					out.writeDouble(values[i]);
			}
		}
	}

	@Override
	public void read(DataInput in) throws IOException {
		int length = in.readInt();
		double[] values = new double[length];
		if(length > 0) {
			if(in instanceof MatrixBlockDataInput mbin)
				mbin.readDoubleArray(length, values);
			else {
				for(int i = 0; i < length; i++)
					values[i] = in.readDouble();
			}
		}
		_values = values;
	}
}
