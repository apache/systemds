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

package org.apache.sysds.runtime.instructions.cp;

import org.apache.sysds.common.Opcodes;
import org.apache.sysds.common.Types.ValueType;
import org.apache.sysds.runtime.compress.CompressedMatrixBlock;
import org.apache.sysds.runtime.controlprogram.caching.CacheableData;
import org.apache.sysds.runtime.controlprogram.caching.MatrixObject;
import org.apache.sysds.runtime.controlprogram.context.ExecutionContext;
import org.apache.sysds.runtime.data.DenseBlockFP64DEDUP;
import org.apache.sysds.runtime.lineage.LineageItem;
import org.apache.sysds.runtime.matrix.data.LibCommonsMath;
import org.apache.sysds.runtime.matrix.data.LibMatrixAgg;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.runtime.matrix.operators.Operator;
import org.apache.sysds.runtime.matrix.operators.UnaryOperator;

public class UnaryMatrixCPInstruction extends UnaryCPInstruction {
	protected UnaryMatrixCPInstruction(Operator op, CPOperand in, CPOperand out, String opcode, String instr) {
		super(CPType.Unary, op, in, out, opcode, instr);
	}

	@Override
	public void processInstruction(ExecutionContext ec) {
		MatrixObject inObj = ec.getMatrixObject(input1);
		MatrixBlock inBlock = inObj.acquireRead();
		MatrixBlock retBlock = null;
		boolean inPlaceLocked = false;
		boolean detachInput = !input1.getName().equals(output.getName());

		try {
			if(LibCommonsMath.isSupportedUnaryOperation(getOpcode())) {
				retBlock = LibCommonsMath.unaryOperations(inBlock, getOpcode());
			}
			else {
				UnaryOperator uOp = (UnaryOperator) _optr;

				boolean supportsInPlace = !(inBlock instanceof CompressedMatrixBlock)
					&& !(inBlock.getDenseBlock() instanceof DenseBlockFP64DEDUP)
					&& !LibMatrixAgg.isSupportedUnaryOperator(uOp)
					&& (!inBlock.isInSparseFormat() || uOp.sparseSafe);

				if(uOp.isInplace() && supportsInPlace && !inObj.hasValidLineage()
					&& !ec.getVariables().hasOtherReference(input1.getName(), inObj)
					&& inObj.tryUpgradeReadToInPlace())
				{
					inPlaceLocked = true;
					retBlock = inBlock.unaryOperations(uOp, new MatrixBlock());
				}
				else {
					UnaryOperator nonInPlaceOp = uOp.isInplace()
						? new UnaryOperator(uOp.fn, uOp.getNumThreads(), false)
						: uOp;
					retBlock = inBlock.unaryOperations(nonInPlaceOp, new MatrixBlock());
					if(checkGuardedRepresentationChange(inBlock, retBlock))
						retBlock.examSparsity();
				}
			}
		}
		finally {
			if(inPlaceLocked)
				inObj.releaseInPlace(detachInput && retBlock != null);
			else
				ec.releaseMatrixInput(input1.getName());
		}

		if(getOpcode().equals(Opcodes.DET.toString())) {
			var scalar = ScalarObjectFactory.createScalarObject(
				ValueType.FP64, retBlock.get(0, 0));
			ec.setVariable(output.getName(), scalar);
			return;
		}

		LineageItem lin = (!inObj.hasValidLineage() || !inObj.getCacheLineage().isLeaf()
			|| CacheableData.isBelowCachingThreshold(retBlock)) ? null
			: getCacheLineageItem(inObj.getCacheLineage());

		ec.setMatrixOutputAndLineage(output, retBlock, lin);
	}
	
	public LineageItem getCacheLineageItem(LineageItem input) {
		return new LineageItem(getOpcode(), new LineageItem[]{input});
	}
}
