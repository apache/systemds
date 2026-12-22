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

package org.apache.sysds.runtime.ooc.cache.io;

import org.apache.sysds.runtime.data.SparseBlock;
import org.apache.sysds.runtime.data.SparseBlockCOO;
import org.apache.sysds.runtime.data.SparseBlockCSR;
import org.apache.sysds.runtime.instructions.spark.data.IndexedMatrixValue;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.runtime.ooc.cache.packed.PackedBlock;
import org.apache.sysds.runtime.ooc.cache.packed.ReblockStagingPack;
import org.apache.sysds.runtime.ooc.cache.packed.StagingPack;
import org.apache.sysds.runtime.ooc.data.DenseVectorPartition;
import org.apache.sysds.runtime.ooc.data.HierarchicalIndexedMatrixValue;
import org.apache.sysds.runtime.ooc.data.PackedIndexedMatrixValue;
import org.apache.sysds.runtime.ooc.data.PartialMatrixBlock;

import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

public final class SpillableObjectRegistry {
	private static final byte INDEXED_MATRIX_VALUE = 1;
	private static final byte PACKED_BLOCK = 2;
	private static final byte REBLOCK_STAGING = 3;
	private static final byte SUBDIVISION_STAGING = 6;
	private static final byte PACKED_INDEXED_MATRIX_VALUE = 8;
	private static final byte HIERARCHICAL_INDEXED_MATRIX_VALUE = 9;
	private static final byte DENSE_VECTOR_PARTITION = 11;
	private static final byte PARTIAL_MATRIX_BLOCK = 12;

	private static final byte SPARSE_MCSR = 0;
	private static final byte SPARSE_COO = 1;
	private static final byte SPARSE_CSR = 2;

	private SpillableObjectRegistry() {
	}

	public static MatrixBlock copyMatrixBlock(MatrixBlock block) {
		return block.isInSparseFormat() && block.getSparseBlock() != null ?
			new MatrixBlock(block, block.getSparseBlock().getSparseBlockType(), true) :
			new MatrixBlock(block, block.isInSparseFormat());
	}

	public static void writeMatrixBlock(DataOutput out, MatrixBlock block) throws IOException {
		byte format = SPARSE_MCSR;
		if(block.isInSparseFormat() && block.getSparseBlock() instanceof SparseBlockCOO)
			format = SPARSE_COO;
		else if(block.isInSparseFormat() && block.getSparseBlock() instanceof SparseBlockCSR)
			format = SPARSE_CSR;
		out.writeByte(format);
		block.write(out);
	}

	public static MatrixBlock readMatrixBlock(DataInput in) throws IOException {
		byte format = in.readByte();
		MatrixBlock block = new MatrixBlock();
		SparseBlock.Type type = format == SPARSE_COO ? SparseBlock.Type.COO :
			format == SPARSE_CSR ? SparseBlock.Type.CSR : SparseBlock.Type.MCSR;
		block.readFields(in, type);
		return block;
	}

	public static void write(DataOutput out, SpillableObject obj) throws IOException {
		byte type = typeOf(obj);
		out.writeByte(type);
		if(type == INDEXED_MATRIX_VALUE) {
			IndexedMatrixValue indexed = (IndexedMatrixValue) obj;
			indexed.getIndexes().write(out);
			writeMatrixBlock(out, (MatrixBlock) indexed.getValue());
			return;
		}
		obj.write(out);
	}

	public static SpillableObject read(DataInput in) throws IOException {
		byte type = in.readByte();
		switch(type) {
			case HIERARCHICAL_INDEXED_MATRIX_VALUE: {
				HierarchicalIndexedMatrixValue value = new HierarchicalIndexedMatrixValue();
				value.read(in);
				return value;
			}
			case PACKED_INDEXED_MATRIX_VALUE: {
				PackedIndexedMatrixValue value = new PackedIndexedMatrixValue();
				value.read(in);
				return value;
			}
			case SUBDIVISION_STAGING: {
				StagingPack pack = new StagingPack();
				pack.read(in);
				return pack;
			}
			case INDEXED_MATRIX_VALUE: {
				IndexedMatrixValue matrix = new IndexedMatrixValue();
				matrix.getIndexes().readFields(in);
				matrix.setValue(readMatrixBlock(in));
				return matrix;
			}
			case REBLOCK_STAGING: {
				ReblockStagingPack pack = new ReblockStagingPack();
				pack.read(in);
				return pack;
			}
			case PACKED_BLOCK: {
				PackedBlock packed = new PackedBlock();
				packed.read(in);
				return packed;
			}
			case DENSE_VECTOR_PARTITION: {
				DenseVectorPartition part = new DenseVectorPartition();
				part.read(in);
				return part;
			}
			case PARTIAL_MATRIX_BLOCK: {
				PartialMatrixBlock partial = new PartialMatrixBlock();
				partial.read(in);
				return partial;
			}
			default:
				throw new IOException("Unknown spillable object type: " + type);
		}
	}

	private static byte typeOf(SpillableObject obj) throws IOException {
		if(obj instanceof HierarchicalIndexedMatrixValue)
			return HIERARCHICAL_INDEXED_MATRIX_VALUE;
		if(obj instanceof PackedIndexedMatrixValue)
			return PACKED_INDEXED_MATRIX_VALUE;
		if(obj instanceof StagingPack)
			return SUBDIVISION_STAGING;
		if(obj instanceof IndexedMatrixValue)
			return INDEXED_MATRIX_VALUE;
		if(obj instanceof ReblockStagingPack)
			return REBLOCK_STAGING;
		if(obj instanceof PackedBlock)
			return PACKED_BLOCK;
		if(obj instanceof DenseVectorPartition)
			return DENSE_VECTOR_PARTITION;
		if(obj instanceof PartialMatrixBlock)
			return PARTIAL_MATRIX_BLOCK;
		throw new IOException("Unsupported spillable object type: " + obj.getClass().getName());
	}
}
