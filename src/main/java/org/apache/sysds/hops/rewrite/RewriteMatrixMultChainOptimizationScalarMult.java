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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.apache.commons.lang3.mutable.MutableInt;
import org.apache.sysds.common.Types;
import org.apache.sysds.hops.AggBinaryOp;
import org.apache.sysds.hops.Hop;
import org.apache.sysds.hops.HopsException;
import org.apache.sysds.runtime.util.CollectionUtils;
import org.apache.sysds.utils.Explain;

import static org.apache.sysds.common.Types.OpOp2.MULT;

/**
 * Determines the optimal execution order for a chain of matrix multiplications with scalar multiplication. The
 * optimization uses dynamic programming to minimize the number of computations in the runtime layer.
 */
public class RewriteMatrixMultChainOptimizationScalarMult extends HopRewriteRule {

	@Override
	public ArrayList<Hop> rewriteHopDAGs(ArrayList<Hop> roots, ProgramRewriteStatus state) {
		if(roots == null)
			return null;

		for(Hop h : roots)
			ruleOptimizeMMChains(h, state);

		return roots;
	}

	@Override
	public Hop rewriteHopDAG(Hop root, ProgramRewriteStatus state) {
		if(root == null)
			return null;

		ruleOptimizeMMChains(root, state);

		return root;
	}

	/**
	 * Iterates through all Hops in the DAG to find chains that need to be optimized.
	 */
	private void ruleOptimizeMMChains(Hop hop, ProgramRewriteStatus state) {
		if(!hop.isVisited()) {
			if(HopRewriteUtils.isMatrixMultiply(hop) && !((AggBinaryOp) hop).hasLeftPMInput() ||
				HopRewriteUtils.isScalarMatrixBinaryMult(hop)) {
				// optimize the chain with hop as root
				// the root may change if the DAG has been modified
				hop = prepAndOptimizeMMChain(hop, state);
			}

			List<Hop> inputs = hop.getInput();
			for(int i = 0; i < inputs.size(); i++)
				ruleOptimizeMMChains(inputs.get(i), state);

			hop.setVisited();
		}
	}

	/**
	 * Identifies the matrix multiplication chain with given hop as root and optimizes it.
	 */
	private Hop prepAndOptimizeMMChain(Hop hop, ProgramRewriteStatus state) {
		if(LOG.isTraceEnabled()) {
			LOG.trace("MM Chain Optimization for HOP: (" + hop.getClass().getSimpleName() + ", " + hop.getHopID() + ", "
				+ hop.getName() + ")");
		}

		// identify the matrix multiplication chain
		ArrayList<Hop> mmOperators = new ArrayList<>();
		ArrayList<Hop> smOperators = new ArrayList<>();
		ArrayList<Hop> mmChain = new ArrayList<>();
		ArrayList<Hop> scalars = new ArrayList<>();
		mmChain.add(hop);

		// iterate over the chain and expand matrix multiplications while collecting the scalars
		int mmChainIndex = 0;
		while(mmChainIndex < mmChain.size()) {
			boolean expandableMM = false;

			Hop h = mmChain.get(mmChainIndex);

			if(isScalarScalarMult(h)) {
				scalars.add(h);
				mmChain.remove(mmChainIndex);
				continue;
			}

			while(HopRewriteUtils.isScalarMatrixBinaryMult(h) && !h.isVisited() &&
				!(h.getParent().size() > 1 || inputCount(h.getParent().get(0), h) > 1)) {
				h.setVisited();
				Hop l = h.getInput(0);
				Hop r = h.getInput(1);
				// collect scalars
				smOperators.add(h);
				if(l.isScalar()) {
					h = r;
					scalars.add(l);
				}
				else {
					h = l;
					scalars.add(r);
				}
				mmChain.set(mmChainIndex, h);
			}

			if(HopRewriteUtils.isMatrixMultiply(h) && !h.isVisited()) {
				// check if h can be expanded: output only used once
				expandableMM = !(h.getParent().size() > 1 || inputCount(h.getParent().get(0), h) > 1) &&
					inputsAreDistinctOrLeaves(h);
			}

			h.setVisited();

			if(!expandableMM) {
				mmChainIndex++;
			}
			else {
				List<Hop> tempList = h.getInput();
				if(tempList.size() != 2) {
					throw new HopsException(hop.printErrorLocation()
						+ "Hops::rule_OptimizeMMChain(): AggBinary must have exactly two inputs.");
				}

				// expand
				mmOperators.add(h);
				mmChain.set(mmChainIndex, h.getInput(0));
				mmChain.add(mmChainIndex + 1, h.getInput(1));
			}
		}

		if(LOG.isTraceEnabled()) {
			LOG.trace("Identified MM Chain: ");
			for(Hop h : mmChain) {
				logTraceHop(h, 1);
			}
			for(Hop h : scalars) {
				logTraceHop(h, 1);
			}
		}

		if(mmChain.size() > 1)
			return optimizeMMChain(hop, mmChain, mmOperators, scalars, smOperators, state);

		// size 1
		if(scalars.isEmpty() || HopRewriteUtils.isScalarMatrixBinaryMult(hop)) {
			return hop;
		}
		else {
			clearLinksWithinChain(hop, smOperators);

			Hop parent = hop.getParent().get(0);
			Hop matrix = mmChain.get(0);
			// multiply scalars first, then multiply with matrix
			Hop scalar = multiplyScalars(scalars, smOperators, 0, scalars.size(),
				new MutableInt(smOperators.size() - 1));
			Hop root = smOperators.get(0);

			HopRewriteUtils.addChildReference(root, matrix);
			HopRewriteUtils.addChildReference(root, scalar);
			root.refreshSizeInformation();
			HopRewriteUtils.replaceChildReference(parent, hop, root);
			return root;
		}
	}

	/**
	 * Clears the links within the chain, optimizes it using dynamic programming, and relinks the hops according to the
	 * optimal order.
	 */
	protected Hop optimizeMMChain(Hop hop, ArrayList<Hop> mmChain, ArrayList<Hop> mmOperators, ArrayList<Hop> scalars,
		ArrayList<Hop> smOperators, ProgramRewriteStatus state) {

		double[] dimsArray = new double[mmChain.size() + 1];
		boolean dimsKnown = getDimsArray(hop, mmChain, dimsArray);

		if(dimsKnown) {
			// clear the links between hops within the identified chain
			clearLinksWithinChain(hop, mmOperators);
			clearLinksWithinChain(hop, smOperators);

			int size = applyChinsSufficientCondition(mmChain, mmOperators, dimsArray);

			// find the optimal order using dynamic programming
			int[] split = mmChainDP(dimsArray, size);

			// relink the hops
			Hop parent = hop.getParent().get(0);
			MinMatrix min = new MinMatrix();
			Hop root = mmChainRelinkHops(0, size - 1, mmChain, mmOperators, new MutableInt(size - 2), split, 1, size,
				min);

			if(!root.equals(hop))
				HopRewriteUtils.replaceChildReference(parent, hop, root);

			if(scalars.isEmpty())
				return root;

			// multiply scalars first, then multiply with min matrix
			Hop minMatrix = min.hop;
			Hop scalar = multiplyScalars(scalars, smOperators, 0, scalars.size(),
				new MutableInt(smOperators.size() - 1));
			Hop mult = smOperators.get(0);
			Hop p = minMatrix.getParent().get(0);

			HopRewriteUtils.addChildReference(mult, scalar);
			HopRewriteUtils.addChildReference(mult, minMatrix);
			mult.refreshSizeInformation();
			HopRewriteUtils.replaceChildReference(p, minMatrix, mult);

			if(LOG.isTraceEnabled()) {
				LOG.trace("Optimal MM Chain: ");
				logTraceHop(root, 0);
			}

			return root;
		}
		return hop;
	}

	protected Hop multiplyScalars(ArrayList<Hop> scalars, ArrayList<Hop> smOperators, int start, int stop,
		MutableInt smIdx) {
		if(start == stop - 1)
			return scalars.get(start);
		int mid = (int) Math.floor((double) (start + stop) / 2);
		Hop l = multiplyScalars(scalars, smOperators, start, mid, smIdx);
		Hop r = multiplyScalars(scalars, smOperators, mid, stop, smIdx);
		return addOperator(l, r, smOperators, smIdx);
	}

	/**
	 * Applies a sufficient condition proposed by Chin to identify matrix multiplications that are guaranteed to occur
	 * together in an optimal computation order, reducing the search space for dynamic programming. Based on: Francis Y.
	 * Chin, "An O(n) Algorithm for Determining a Near-Optimal Computation Order of Matrix Chain Products",
	 * Communications of the ACM, Vol. 21, No. 7, July 1978, pp. 544-549.
	 */
	protected int applyChinsSufficientCondition(ArrayList<Hop> mmChain, ArrayList<Hop> mmOperators,
		double[] dimsArray) {
		// check if the sufficient condition holds for matrices with dimension a x b and b x c
		// 1/a + 1/c > 1/b + 1/minDim
		// minDim*b*(c+a) > a*c*(minDim+b)

		int n = mmChain.size();

		// find min matrix dimension
		long minDim = Long.MAX_VALUE;
		for(int i = 0; i <= n; i++) {
			long d = (long) dimsArray[i];
			if(d < minDim)
				minDim = d;
		}

		int pruned = 0;
		int size = 0;
		for(int k = 0; k < n; k++) {

			if(size != k) {
				mmChain.set(size, mmChain.get(k));
				dimsArray[size + 1] = dimsArray[k + 1];
			}
			size++;

			while(size >= 2) {
				long a = (long) dimsArray[size - 2];
				long b = (long) dimsArray[size - 1];
				long c = (long) dimsArray[size];

				if(!(minDim * b * (a + c) > a * c * (minDim + b)))
					break;

				Hop l = mmChain.get(size - 2);
				Hop r = mmChain.get(size - 1);

				Hop mm = mmOperators.get(n - 2 - pruned);
				mm.addInput(l);
				mm.addInput(r);
				mm.refreshSizeInformation();

				mmChain.set(size - 2, mm);
				dimsArray[size - 1] = dimsArray[size];
				size--;
				pruned++;
			}
		}
		return size;
	}

	/**
	 * Core method for performing dynamic programming on a given array of matrix dimensions. Thomas H. Cormen, Charles
	 * E. Leiserson, Ronald L. Rivest, Clifford Stein Introduction to Algorithms, Third Edition, MIT Press, page 395.
	 */
	private static int[] mmChainDP(double[] dimArray, int size) {
		// i * n + j
		double[] costTable = new double[size * size];
		int[] splitTable = new int[size * size];
		Arrays.fill(splitTable, -1);

		// compute cost optimal chains for increasing chain lengths
		for(int l = 2; l <= size; l++) {
			for(int i = 0; i < size - l + 1; i++) {
				int j = i + l - 1;

				int idx = i * size + j;
				// find min cost for subchain (i,j)
				costTable[idx] = Double.MAX_VALUE;

				for(int k = i; k <= j - 1; k++) {
					// mult cost for split index k
					double costM = dimArray[i] * dimArray[k + 1] * dimArray[j + 1];
					int idxL = i * size + k;
					int idxR = (k + 1) * size + j;
					double cost = costTable[idxL] + costTable[idxR] + costM;
					if(cost < costTable[idx]) {
						costTable[idx] = cost;
						splitTable[idx] = k;
					}
				}
			}
		}
		return splitTable;
	}

	/**
	 * Relinks the hops according to the optimal matrix multiplication order
	 * 
	 * @param i           start index of the current subchain
	 * @param j           end index of the current subchain
	 * @param mmChain     basic operands in the matrix multiplication chain
	 * @param mmOperators Hops that store the intermediate results in the chain <strong>For example:</strong> A = B %*%
	 *                    (C %*% D), mmChain contains three hops (B, C, D), while mmOperators contains two hops (one for
	 *                    each matrix multiplication)
	 * @param mmIdx       index of the next intermediate operator in mmOperators
	 * @param splitTable  optimal splitTable
	 * @param level       current recursion level
	 * @param size        size of total mmChain
	 * @param min         Hop with min dimensions
	 */
	protected final Hop mmChainRelinkHops(int i, int j, ArrayList<Hop> mmChain, ArrayList<Hop> mmOperators,
		MutableInt mmIdx, int[] splitTable, int level, int size, MinMatrix min) {
		// single matrix: end of recursion
		if(i == j) {
			Hop h = mmChain.get(i);
			min.compare(h);
			return h;
		}

		int idx = i * size + j;
		int k = splitTable[idx];

		Hop l = mmChainRelinkHops(i, k, mmChain, mmOperators, mmIdx, splitTable, level + 1, size, min);
		Hop r = mmChainRelinkHops(k + 1, j, mmChain, mmOperators, mmIdx, splitTable, level + 1, size, min);

		Hop h = addOperator(l, r, mmOperators, mmIdx);
		min.compare(h);

		return h;
	}

	protected static final class MinMatrix {
		Hop hop = null;
		long size = Long.MAX_VALUE;

		void compare(Hop h) {
			long a = h.getDim1() * h.getDim2();
			if(a < size) {
				size = a;
				hop = h;
			}
		}
	}

	/**
	 * Clears the input and parent links for hops in mmChain.
	 */
	protected static void clearLinksWithinChain(Hop hop, ArrayList<Hop> operators) {
		for(int i = 0; i < operators.size(); i++) {
			Hop op = operators.get(i);
			if(op.getInput().size() != 2 || (i > 0 && op.getParent().size() > 1)) {
				throw new HopsException(
					hop.printErrorLocation() + "Unexpected error while applying optimization on matrix-mult chain. \n");
			}
			Hop input1 = op.getInput(0);
			Hop input2 = op.getInput(1);

			op.getInput().clear();
			input1.getParent().remove(op);
			input2.getParent().remove(op);
		}
	}

	/**
	 * Obtains all dimension information of the chain and constructs the dimArray. If all dimensions are known, it
	 * returns true; otherwise,the mmchain rewrite should be ended without modifications.
	 */
	protected static boolean getDimsArray(Hop hop, ArrayList<Hop> chain, double[] dimsArray) {
		for(int i = 0; i < chain.size(); i++) {
			Hop h = chain.get(i);
			long d1 = h.getDim1();
			long d2 = h.getDim2();

			// unknown dim
			if(d1 <= 0 || d2 <= 0)
				return false;

			if(i == 0)
				dimsArray[0] = d1;
			else if(dimsArray[i] != d1) {
				throw new HopsException(hop.printErrorLocation()
					+ "Hops::optimizeMMChain() : Matrix Dimension Mismatch: " + dimsArray[i] + " != " + d1);
			}
			dimsArray[i + 1] = d2;
		}
		return true;
	}

	private static Hop addOperator(Hop l, Hop r, ArrayList<Hop> operators, MutableInt opIdx) {
		int idx = opIdx.intValue();
		Hop op = operators.get(idx);
		HopRewriteUtils.addChildReference(op, l);
		HopRewriteUtils.addChildReference(op, r);
		op.refreshSizeInformation();
		op.setVisited();
		opIdx.decrement();
		return op;
	}

	private static int inputCount(Hop p, Hop h) {
		return CollectionUtils.cardinality(h, p.getInput());
	}

	private static boolean inputsAreDistinctOrLeaves(Hop h) {
		Hop in = h.getInput(0);
		if(in.getInput().isEmpty())
			return true;
		return !in.equals(h.getInput(1));
	}

	private static boolean isScalarScalarMult(Hop h) {
		return HopRewriteUtils.isBinary(h, MULT) && (h.getInput().get(0).getDataType() == Types.DataType.SCALAR &&
			h.getInput().get(1).getDataType() == Types.DataType.SCALAR);
	}

	private static void logTraceHop(Hop hop, int level) {
		String offset = Explain.getIdentation(level);
		if(HopRewriteUtils.isMatrixMultiply(hop) || HopRewriteUtils.isBinary(hop, MULT)) {
			LOG.trace(offset + "(");
			logTraceHop(hop.getInput(0), level + 1);
			logTraceHop(hop.getInput(1), level + 1);
			LOG.trace(offset + ")");
		}
		else
			LOG.trace(offset + "Hop " + hop.getName() + "(" + hop.getClass().getSimpleName() + ", " + hop.getHopID()
				+ ")" + " " + hop.getDim1() + "x" + hop.getDim2());
	}
}
