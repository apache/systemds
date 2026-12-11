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

package org.apache.sysds.hops.estim;

import org.apache.commons.lang3.ArrayUtils;
import org.apache.commons.logging.Log;
import org.apache.commons.logging.LogFactory;
import org.apache.sysds.hops.HopsException;
import org.apache.sysds.hops.OptimizerUtils;
import org.apache.sysds.hops.estim.EstimatorBasicAvg.ScalarSparsity;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.runtime.meta.DataCharacteristics;

public abstract class SparsityEstimator 
{
	protected static final Log LOG = LogFactory.getLog(SparsityEstimator.class.getName());
	
	//internal configuration
	public static boolean MULTI_THREADED_BUILD = false;
	public static boolean MULTI_THREADED_ESTIM = false;
	public static final int MIN_PAR_THRESHOLD = 10 * 1024;
	
	private static OpCode[] EXACT_META_DATA_OPS = new OpCode[] {
		OpCode.EQZERO, OpCode.NEQZERO, OpCode.CBIND,
		OpCode.RBIND, OpCode.TRANS, OpCode.DIAG, OpCode.RESHAPE
	};

	private static OpCode[] UNARY_OPS = new OpCode[] {
		OpCode.EQZERO, OpCode.NEQZERO, OpCode.TRANS, OpCode.DIAG, OpCode.RESHAPE
	};

	public static enum OpCode {
		MM, 
		MULT, PLUS, EQZERO, NEQZERO,
		CBIND, RBIND, 
		TRANS, DIAG, RESHAPE;

		public boolean isBinaryOp() {
			return !ArrayUtils.contains(UNARY_OPS, this);
		}
	}
	
	/**
	 * Estimates the output sparsity of a DAG of matrix multiplications
	 * for the given operator graph of a single root node.
	 * 
	 * @param root DAG root node
	 * @return output sparsity information
	 */
	public abstract SparsityInformation estim(MMNode root);
	
	
	/**
	 * Estimates the output sparsity for a single matrix multiplication.
	 * 
	 * @param m1 left-hand-side operand
	 * @param m2 right-hand-side operand
	 * @return sparsity
	 */
	public abstract double estim(MatrixBlock m1, MatrixBlock m2);
	
	/**
	 * Estimates the output sparsity for a given binary operation.
	 * 
	 * @param m1 left-hand-side operand
	 * @param m2 right-hand-side operand
	 * @param op operator code
	 * @return sparsity
	 */
	public abstract double estim(MatrixBlock m1, MatrixBlock m2, OpCode op);
	
	/**
	 * Estimates the output sparsity for a given unary operation.
	 * 
	 * @param m left-hand-side operand
	 * @param op operator code
	 * @return sparsity
	 */
	public abstract double estim(MatrixBlock m, OpCode op);

	public MMNode getInputMMNode(MatrixBlock mb) {
		MMNode node = new MMNode(mb);
		estim(node);
		return node;
	}

	protected abstract SparsityInformation getCachedSparsityInformation(MMNode node);

	protected boolean isExactMetadataOp(OpCode op) {
		return ArrayUtils.contains(EXACT_META_DATA_OPS, op);
	}

	protected boolean isExactMetadataOp(OpCode op, int clen) {
		return ArrayUtils.contains(EXACT_META_DATA_OPS, op)
			&& (op != OpCode.DIAG || clen == 1);
	}

	protected ScalarSparsity estimExactMetaData(DataCharacteristics dc1, DataCharacteristics dc2, OpCode op) {
		if(dc1 == null || (dc2 == null && op.isBinaryOp()))
			return null;
		if(dc2 == null)
			return estimExactMetaData((int)dc1.getRows(), (int)dc1.getCols(), dc1.getNonZeros(), -1, -1, -1, op);
		return estimExactMetaData((int)dc1.getRows(), (int)dc1.getCols(), dc1.getNonZeros(),
			(int)dc2.getRows(), (int)dc2.getCols(), dc2.getNonZeros(), op);
	}

	protected ScalarSparsity estimExactMetaData(SparsityInformation spInfo1, SparsityInformation spInfo2, OpCode op) {
		if(spInfo1 == null || (spInfo2 == null && op.isBinaryOp()))
			return null;
		if(spInfo2 == null)
			return estimExactMetaData(spInfo1.getNumRows(), spInfo1.getNumColumns(), spInfo1.getNnz(),
				-1, -1, -1, op);
		return estimExactMetaData(spInfo1.getNumRows(), spInfo1.getNumColumns(), spInfo1.getNnz(),
			spInfo2.getNumRows(), spInfo2.getNumColumns(), spInfo2.getNnz(), op);
	}

	protected ScalarSparsity estimExactMetaData(int r1, int c1, double sp1,
		int r2, int c2, double sp2, OpCode op) {
		return estimExactMetaData(r1, c1, OptimizerUtils.getNnz(r1, c1, sp1),
			r2, c2, OptimizerUtils.getNnz(r2, c2, sp2), op);
	}

	// TODO: change to return type sparsity information (ScalarSparsity)
	protected ScalarSparsity estimExactMetaData(int r1, int c1, long nnz1,
		int r2, int c2, long nnz2, OpCode op) {
		switch( op ) {
			case EQZERO:
				return new ScalarSparsity(r1, c1,
					OptimizerUtils.getSparsity(r1, c1, r1 * c1 - nnz1));
			case DIAG:
				return (c1 == 1) ?
					new ScalarSparsity(r1, r1, OptimizerUtils.getSparsity(r1, r1, nnz1)) :
					new ScalarSparsity(r1, 1, OptimizerUtils.getSparsity(r1, 1, Math.min(r1, nnz1)));
			// binary operations that preserve sparsity exactly
			case CBIND:
				return new ScalarSparsity(r1, c1 + c2, OptimizerUtils.getSparsity(r1, c1 + c2, nnz1 + nnz2));
			case RBIND:
				return new ScalarSparsity(r1 + r2, c1, OptimizerUtils.getSparsity(r1 + r2, c1, nnz1 + nnz2));
			case TRANS:
				return new ScalarSparsity(c1, r1, OptimizerUtils.getSparsity(c1, r1, nnz1));
			// unary operation that preserve sparsity exactly
			case NEQZERO:
			case RESHAPE:
				return new ScalarSparsity(r1, c1, OptimizerUtils.getSparsity(r1, c1, nnz1));
			default:
				throw new HopsException("Opcode is not an exact meta data operation: "+op.name());
		}
	}
}
