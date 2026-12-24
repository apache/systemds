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

package org.apache.sysds.hops.rewrite;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import org.apache.commons.lang3.mutable.MutableInt;
import org.apache.commons.logging.Log;
import org.apache.commons.logging.LogFactory;
import org.apache.sysds.common.Types.ExecType;
import org.apache.sysds.common.Types.OpOpData;
import org.apache.sysds.conf.ConfigurationManager;
import org.apache.sysds.conf.DMLConfig;
import org.apache.sysds.hops.AggBinaryOp;
import org.apache.sysds.hops.DataOp;
import org.apache.sysds.hops.Hop;
import org.apache.sysds.hops.HopsException;
import org.apache.sysds.hops.OptimizerUtils;
import org.apache.sysds.hops.estim.EstimatorBasicAvg;
import org.apache.sysds.hops.estim.MMNode;
import org.apache.sysds.hops.estim.SparsityEstimator;
import org.apache.sysds.hops.estim.SparsityEstimator.OpCode;
import org.apache.sysds.hops.estim.EstimationUtils.EstimatorType;
import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.controlprogram.caching.MatrixObject;
import org.apache.sysds.runtime.controlprogram.context.ExecutionContext;
import org.apache.sysds.runtime.instructions.InstructionUtils;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.utils.Explain;
import org.apache.sysds.utils.stats.InfrastructureAnalyzer;

public class SparsityOptimizer {
	protected static final Log LOG = LogFactory.getLog(SparsityOptimizer.class.getName());

	private SparsityEstimator _estim;
	private static final double NAIVE_THRESHOLD = 0.3;

	public SparsityOptimizer() {
		_estim = EstimatorType.valueOf(ConfigurationManager.getDMLConfig()
			.getTextValue(DMLConfig.SPARSITY_ESTIMATOR)).getEstimator();
	}

	public static boolean optimizeAndExecute(ArrayList<Hop> roots, ExecutionContext ec) {
		SparsityOptimizer spOpt = new SparsityOptimizer();
		roots = spOpt.optimizeHops(roots, ec);
		// boolean wasExecuted = execute();
		return false;
	}

	public ArrayList<Hop> optimizeHops(ArrayList<Hop> roots, ExecutionContext ec) {
		ArrayList<Hop> ret = new ArrayList<Hop>();
		for(Hop rootHop : roots) {
			if(rootHop.isVisited()) {
				ret.add(rootHop);
				continue;
			}
			if(rootHop instanceof DataOp && ((DataOp)rootHop).isWrite() && rootHop.getInput().size() > 0 &&
				HopRewriteUtils.isMatrixMultiply(rootHop.getInput(0)) && isMMChain(rootHop.getInput())) {
				ret.add(optimizeMMChain(rootHop, ec));
			}
			else {
				ret.add(rootHop);
			}
			rootHop.setVisited();
		}
		return ret;
	}

	private static boolean isMMChain(List<Hop> hopList) {
		boolean ret = true;
		ret &= (hopList != null && hopList.size() > 0);
		for(Hop hop : hopList)
			ret &= isMMChain(hop);
		return ret;
	}

	private static boolean isMMChain(Hop hop) {
		if(HopRewriteUtils.isMatrixMultiply(hop))
			return isMMChain(hop.getInput());
		else if(hop instanceof DataOp)
			return (((DataOp)hop).getOp() == OpOpData.TRANSIENTREAD);
		return false;
	}

	public Hop optimizeMMChain(Hop rootHop, ExecutionContext ec) {
		List<Hop> mmChain = new ArrayList<>();
		List<Hop> mmOperators = new ArrayList<>();
		Hop mmHop = rootHop.getInput(0);
		prepareMMChain(mmHop, mmChain, mmOperators);

		Hop newMMHop = sculptMMChain(mmHop, mmChain, mmOperators, ec);
		if(newMMHop != null) {
			HopRewriteUtils.replaceChildReference(rootHop, mmHop, newMMHop);
			mmHop = newMMHop;
		}

		// print the matrix multiplication chain
		if(LOG.isTraceEnabled()) {
			LOG.trace("SparsityOptimizer: Identified and optimized MM Chain: ");
			for(Hop h : mmChain) {
				logTraceHop(h, 1);
			}
		}

		return rootHop;
	}

	public void prepareMMChain(Hop root, List<Hop> mmChain, List<Hop> mmOperators) {
		root.resetVisitStatus();
		// initialize mmChain with inputs of root hop
		mmOperators.add(root);
		for( Hop hi : root.getInput() )
			mmChain.add(hi);

		// expand each hop to find the entire matrix multiplication chain
		int counter = 0;
		while(counter < mmChain.size()) {
			boolean expandable = true;
			Hop hop = mmChain.get(counter);

			/*
			 * Check if mmChain[i] is expandable:
			 * 1) It must be MATMULT
			 * 2) It must not have been visited already
			 *	(one MATMULT should get expanded only in one chain)
			 * 3) Its output should not be used in multiple places
			 *	(either within chain or outside the chain)
			 */
			expandable &= HopRewriteUtils.isMatrixMultiply(hop) && !((AggBinaryOp)hop).hasLeftPMInput();
			expandable &= !hop.isVisited();
			expandable &= !(hop.getParent().size() > 1);

			hop.setVisited();

			if(!expandable) {
				counter += 1;
			}
			else {
				List<Hop> tempList = mmChain.get(counter).getInput();
				// add current operator to mmOperators and its input nodes to mm chain
				mmOperators.add(mmChain.get(counter));
				mmChain.set(counter, tempList.get(0));
				mmChain.add(counter + 1, tempList.get(1));
			}
		}
	}

	/**
	 * Obtains all dimension information of the chain and constructs the dimArray.
	 * If all dimensions are known it returns true; othrewise the mmchain rewrite
	 * should be ended without modifications.
	 *
	 * @param hop high-level operator
	 * @param chain list of high-level operators
	 * @param dimsArray dimension array
	 * @return true if all dimensions known
	 */
	protected static boolean getDimsArray(Hop hop, List<Hop> chain, double[] dimsArray, ExecutionContext ec) {
		boolean dimsKnown = true;

		// Build the array containing dimensions from all matrices in the chain
		// check the dimensions in the matrix chain to insure all dimensions are known
		for(int i = 0; i < chain.size(); i++) {
			Hop currentHop = chain.get(i);
			if((currentHop.getDim1() <= 0 || currentHop.getDim2() <= 0)) {
				if(currentHop.isMatrix() && ec.containsVariable(currentHop.getName())) {
					MatrixObject mo = ec.getMatrixObject(currentHop.getName());
					currentHop.setDim(0, mo.getDim(0));
					currentHop.setDim(1, mo.getDim(1));
				}
				dimsKnown = false;
				break;
			}
		}

		if(dimsKnown) { //populate dims array if all dims known
			for(int i = 0; i < chain.size(); i++) {
				if(i == 0) {
					dimsArray[i] = chain.get(i).getDim1();
					if(dimsArray[i] <= 0) {
						throw new HopsException(hop.printErrorLocation() +
								"Hops::optimizeMMChain() : Invalid Matrix Dimension: "+ dimsArray[i]);
					}
				}
				else if(chain.get(i - 1).getDim2() != chain.get(i).getDim1()) {
					throw new HopsException(hop.printErrorLocation() +
						"Hops::optimizeMMChain() : Matrix Dimension Mismatch: " +
						chain.get(i - 1).getDim2()+" != "+chain.get(i).getDim1());
				}

				dimsArray[i + 1] = chain.get(i).getDim2();
				if(dimsArray[i + 1] <= 0) {
					throw new HopsException(hop.printErrorLocation() +
							"Hops::optimizeMMChain() : Invalid Matrix Dimension: " + dimsArray[i + 1]);
				}
			}
		}
		return dimsKnown;
	}

	protected static void clearLinksWithinChain(Hop hop, List<Hop> operators) {
		for(int i=0; i < operators.size(); i++) {
			Hop op = operators.get(i);
			if(op.getInput().size() != 2 || (i != 0 && op.getParent().size() > 1)) {
				throw new HopsException(hop.printErrorLocation() +
					"Unexpected error while applying optimization on matrix-mult chain.\n");
			}
			Hop input1 = op.getInput().get(0);
			Hop input2 = op.getInput().get(1);

			op.getInput().clear();
			input1.getParent().remove(op);
			input2.getParent().remove(op);
		}
	}

	/**
	 * mmChainRelinkHops(): This method gets invoked after finding the optimal
	 * order (split[][]) from dynamic programming. It relinks the Hops that are
	 * part of the mmChain.
	 * @param mmChain : basic operands in the entire matrix multiplication chain.
	 * @param mmOperators : Hops that store the intermediate results in the chain.
	 *   For example: A = B %*% (C %*% D) there will be three Hops in
	 *   mmChain (B,C,D), and two Hops in mmOperators (one for each * %*%).
	 * @param h high level operator
	 * @param i array index i
	 * @param j array index j
	 * @param opIndex operator index
	 * @param split optimal order
	 * @param level log level
	 */
	protected final void mmChainRelinkHops(Hop h, int i, int j, List<Hop> mmChain,
		List<Hop> mmOperators, MutableInt opIndex, int[][] split, int level) {
		//NOTE: the opIndex is a MutableInt in order to get the correct positions
		//in ragged chains like ((((a, b), c), (D, E), f), e) that might be given
		//like that by the original scripts variable assignments

		//single matrix - end of recursion
		if(i == j) {
			logTraceHop(h, level);
			return;
		}

		if(LOG.isTraceEnabled()) {
			String offset = Explain.getIdentation(level);
			LOG.trace(offset + "(");
		}

		// Set Input1 for current Hop h
		if(i == split[i][j]) {
			h.getInput().add(mmChain.get(i));
			mmChain.get(i).getParent().add(h);
		}
		else {
			int ix = opIndex.getValue();
			opIndex.increment();
			h.getInput().add(mmOperators.get(ix));
			mmOperators.get(ix).getParent().add(h);
		}

		// Set Input2 for current Hop h
		if(split[i][j] + 1 == j) {
			h.getInput().add(mmChain.get(j));
			mmChain.get(j).getParent().add(h);
		}
		else {
			int ix = opIndex.getValue();
			opIndex.increment();
			h.getInput().add(mmOperators.get(ix));
			mmOperators.get(ix).getParent().add(h);
		}

		// Find children for both the inputs
		mmChainRelinkHops(h.getInput().get(0), i, split[i][j], mmChain, mmOperators, opIndex, split, level+1);
		mmChainRelinkHops(h.getInput().get(1), split[i][j] + 1, j, mmChain, mmOperators, opIndex, split, level+1);

		// Propagate properties of input hops to current hop h
		h.refreshSizeInformation();

		if(LOG.isTraceEnabled()){
			String offset = Explain.getIdentation(level);
			LOG.trace(offset + ")");
		}
	}

	private MatrixBlock rComputeMMChain(Hop hop, List<MatrixBlock> leftToRightInputs) {
		if(hop instanceof DataOp)
			return leftToRightInputs.remove(0);
		else if(HopRewriteUtils.isMatrixMultiply(hop)) {
			int localParallelism = InfrastructureAnalyzer.getLocalParallelism();

			Hop leftHop = hop.getInput(0);
			Hop rightHop = hop.getInput(1);
			MatrixBlock lhs = rComputeMMChain(leftHop, leftToRightInputs);
			MatrixBlock rhs = rComputeMMChain(rightHop, leftToRightInputs);
			return lhs.aggregateBinaryOperations(lhs, rhs,
				InstructionUtils.getMatMultOperator(localParallelism));
		}
		throw new UnsupportedOperationException("Directly computing result is only supported " +
			"for mm chain and its inputs yet.");
	}

	private MMNode[] precomputeLeafMMs(MMNode[] sketchArray, List<Hop> mmChain,
		List<Hop> mmOperators, ExecutionContext ec) {

		List<MMNode> sketchList = Arrays.asList(sketchArray);
		List<MMNode> newSketchList = new ArrayList<MMNode>();
		Collections.reverse(sketchList);
		ArrayDeque<MMNode> rightToLeftInputNodes = new ArrayDeque<MMNode>(sketchList);
		if(rightToLeftInputNodes.size() != mmChain.size())
			throw new DMLRuntimeException("Input nodes and input hops must have the same length.");
		int localParallelism = InfrastructureAnalyzer.getLocalParallelism();
		EstimatorBasicAvg estimBA = new EstimatorBasicAvg();
		for(int counter = mmOperators.size() - 1; counter >= 0; counter--) {
			Hop mmOp = mmOperators.get(counter);
			if(HopRewriteUtils.isMatrixMultiply(mmOp) && mmOp.getInput(0) instanceof DataOp &&
				mmOp.getInput(1) instanceof DataOp) { // MM with both input data available in memory
				MMNode rightNode = rightToLeftInputNodes.pop();
				MMNode leftNode = rightToLeftInputNodes.pop();
				if(estimBA.estim(leftNode, rightNode, OpCode.MM).getAvgSparsity() > NAIVE_THRESHOLD) {
					// MM is dense: compute directly to obtain real sparsity of intermediate
					String varname = StatementBlockRewriteRule.createCutVarName(false);
					DataOp tRead = HopRewriteUtils.createTransientRead(varname, mmOp);
					MatrixBlock lhs = leftNode.getData();
					MatrixBlock rhs = rightNode.getData();
					// execute matrix multiplication
					MatrixBlock out = lhs.aggregateBinaryOperations(lhs, rhs,
						InstructionUtils.getMatMultOperator(localParallelism));
					// set result in symbol table
					ec.setVariable(varname, ExecutionContext.createMatrixObject(out));
					rightToLeftInputNodes.push(estimBA.getInputMMNode(out));
					mmOperators.remove(counter);
					mmChain.remove(rightToLeftInputNodes.size());
					mmChain.set(rightToLeftInputNodes.size() - 1, tRead);
					List<Hop> parents = mmOp.getParent();
					for(int parentIdx = 0; parentIdx < parents.size(); parentIdx++) {
						Hop parentHop = parents.get(parentIdx);
						HopRewriteUtils.replaceChildReference(parentHop, mmOp, tRead);
					}
					LOG.trace("Directly computed leaf MM " + mmOp.getName() +
						" and replaced by transient read " + tRead.getName());
				}
				else { // MM is sparse: leave MM for sparsity rewrites
					newSketchList.add(rightNode);
					newSketchList.add(leftNode);
				}
			}
			else if(HopRewriteUtils.isMatrixMultiply(mmOp) && mmOp.getInput(0) instanceof DataOp ||
				mmOp.getInput(1) instanceof DataOp) { // MM and only one input is available
				newSketchList.add(rightToLeftInputNodes.pop()); // skip single available input
			}
		}
		Collections.reverse(newSketchList);
		return newSketchList.toArray(MMNode[]::new);
	}

	private boolean checkSparsityPotential(MMNode sketchArray[]) {
		boolean potential = true;
		// ALL inputs are sparse
		potential &= Stream.of(sketchArray).allMatch(node -> node.getSparsityInformation() != null &&
			node.getSparsityInformation().getAvgSparsity() < NAIVE_THRESHOLD);
		// final result is sparse when estimated using basic average estimator
		double decisionSparsity = (new EstimatorBasicAvg()).approximateMatrixMultChain(sketchArray);
		LOG.trace("Decision sparsity estimate of MM Chain result is " + decisionSparsity);
		potential &= decisionSparsity < NAIVE_THRESHOLD;
		return potential;
	}

	private boolean checkPartialSparsityPotential(MMNode sketchArray[]) {
		boolean potential = true;
		// ANY input is sparse
		potential &= Stream.of(sketchArray).anyMatch(node -> node.getSparsityInformation() != null &&
			node.getSparsityInformation().getAvgSparsity() < NAIVE_THRESHOLD);
		// ANY matrix multiplication of two inputs is estimated to being sparse using basic average estimator
		EstimatorBasicAvg estim = new EstimatorBasicAvg();
		potential &= IntStream.range(1, sketchArray.length).anyMatch(idx -> estim.estim(
			sketchArray[idx - 1], sketchArray[idx], OpCode.MM).getAvgSparsity() < NAIVE_THRESHOLD);
		return potential;
	}

	// Optimize the matrix multiplication chain by rewriting it
	// This method can modify the mm chain completely, even re-creating it from scratch is allowed.
	// NOTE: This method should return the new mm hop when re-creating it from scratch.
	private Hop sculptMMChain(Hop mmHop, List<Hop> mmChain, List<Hop> mmOperators, ExecutionContext ec) {
		// Step 2: construct dims array and input matrices
		double[] dimsArray = new double[mmChain.size() + 1];
		MMNode[] sketchArray = new MMNode[mmChain.size()];
		if(getDimsArray(mmHop, mmChain, dimsArray, ec) && // dimensions are known
			getInputMatrixCharacteristics(mmChain, sketchArray, ec)) { // input sparsity is available
			if(checkSparsityPotential(sketchArray) || checkPartialSparsityPotential(sketchArray)) { // performing sparsity estimation is justified
				if(checkPartialSparsityPotential(sketchArray)) {
					sketchArray = precomputeLeafMMs(sketchArray, mmChain, mmOperators, ec);
					if(mmChain.size() == 1)
						return null; // precomputed the entire matrix multiplication chain: nothing left
				}

				// Step 3: clear the links among Hops within the identified chain
				clearLinksWithinChain(mmHop, mmOperators);

				// Step 4: Find the optimal ordering via dynamic programming.
				int size = mmChain.size();
				int[][] split = mmChainDPSparse(dimsArray, sketchArray, mmChain.size());

				// Step 5: Relink the hops using the optimal ordering (split[][]) found from DP.
				LOG.trace("Optimal Sparse MM Chain:");
				mmChainRelinkHops(mmOperators.get(0), 0, size - 1, mmChain, mmOperators, new MutableInt(1), split, 1);
				return null;
			}
			else if(Stream.of(sketchArray).allMatch(node -> node.getData() != null)) {
				long t0 = System.nanoTime();
				String varname = StatementBlockRewriteRule.createCutVarName(false);
				DataOp tRead = HopRewriteUtils.createTransientRead(varname, mmHop);
				MatrixBlock mmChainRes = rComputeMMChain(mmHop, new ArrayList<MatrixBlock>(
					Stream.of(sketchArray).map(node -> node.getData()).collect(Collectors.toList())));
				ec.setVariable(varname, ExecutionContext.createMatrixObject(mmChainRes));
				long t1 = System.nanoTime();
				LOG.trace("Computed the result of the MM chain directly inside the Sparsity Optimizer in " +
					((double)(t1 - t0) / 1000000000) + " sec.");
				return tRead;
			}
		}
		return null;
	}

	private boolean getInputMatrixCharacteristics(List<Hop> chain, MMNode[] sketchArray, ExecutionContext ec) {
		boolean inputMetaAvail = true;

		for(int counter = 0; counter < chain.size(); counter++) {
			Hop currentHop = chain.get(counter);
			inputMetaAvail &= currentHop.isMatrix();
			inputMetaAvail &= currentHop.getExecType() == ExecType.CP;
			inputMetaAvail &= ec.containsVariable(currentHop.getName());
			if(inputMetaAvail) {
				MatrixObject mo = ec.getMatrixObject(currentHop.getName());
				sketchArray[counter] = _estim.getInputMMNode(mo.acquireReadAndRelease());
			}
			else {
				break;
			}
		}

		return inputMetaAvail;
	}

	/**
	 * mmChainDP(): Core method to perform dynamic programming on a given array
	 * of matrix dimensions.
	 *
	 * Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest, Clifford Stein
	 * Introduction to Algorithms, Third Edition, MIT Press, page 395.
	 */
	private int[][] mmChainDPSparse(double[] dimArray, MMNode[] sketchArray, int size) {
		double[][] dpMatrix = new double[size][size]; //min cost table
		MMNode[][] dpMatrixS = new MMNode[size][size]; //min sketch table
		int[][] split = new int[size][size]; //min cost index table

		//init minimum costs for chains of length 1
		for( int i = 0; i < size; i++ ) {
			Arrays.fill(dpMatrix[i], 0);
			Arrays.fill(split[i], -1);
			dpMatrixS[i][i] = sketchArray[i];
		}

		//compute cost-optimal chains for increasing chain sizes
		for(int l = 2; l <= size; l++) { // chain length
			for(int i = 0; i < size - l + 1; i++) { // all possible sub-chains of length l
				int j = i + l - 1;
				// find cost of (i,j)
				dpMatrix[i][j] = Double.MAX_VALUE;
				for( int k = i; k <= j - 1; k++ )
				{
					//construct estimation nodes (w/ lazy propagation and memoization)
					MMNode tmp = new MMNode(dpMatrixS[i][k], dpMatrixS[k+1][j], OpCode.MM);
					_estim.estim(tmp);

					if(tmp.getLeft().getRows() < 0 || tmp.getLeft().getCols() < 0 ||
						tmp.getRight().getRows() < 0 || tmp.getRight().getCols() < 0)
						throw new DMLRuntimeException("Cardinalities are undefined.");
					if(tmp.getLeft().getSparsityInformation().getAvgSparsity() < 0 ||
						tmp.getRight().getSparsityInformation().getAvgSparsity() < 0)
						throw new DMLRuntimeException("Sparsities are undefined.");
					// recursive cost computation
					double cost = dpMatrix[i][k] + dpMatrix[k + 1][j] +
						OptimizerUtils.getSparsity(tmp.getLeft().getDataCharacteristics()) *
							OptimizerUtils.getSparsity(tmp.getRight().getDataCharacteristics()) *
							tmp.getLeft().getRows() * tmp.getLeft().getCols() * tmp.getRight().getCols();

					//prune suboptimal
					if( cost < dpMatrix[i][j] ) {
						dpMatrix[i][j] = cost;
						dpMatrixS[i][j] = tmp;
						split[i][j] = k;
					}
				}

				if(LOG.isTraceEnabled())
					LOG.trace("mmchainoptsparse [i=" + (i + 1) + ",j=" + (j + 1) + "]: costs = " + dpMatrix[i][j]
						+ ", split = " + (split[i][j] + 1));
			}
		}

		return split;
	}

	protected void logTraceHop(Hop hop, int level) {
		if(LOG.isTraceEnabled()) {
			String offset = Explain.getIdentation(level);
			LOG.trace(offset + "Hop " + hop.getName() +
				"(" + hop.getClass().getSimpleName() + ", " + hop.getHopID() + ")" + " " +
				hop.getDim1() + "x" + hop.getDim2() + " sparsity" + hop.getSparsity());
		}
	}
}
