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
import org.apache.sysds.hops.AggBinaryOp;
import org.apache.sysds.hops.Hop;
import org.apache.sysds.hops.HopsException;
import org.apache.sysds.runtime.util.CollectionUtils;
import org.apache.sysds.utils.Explain;

/**
 * Determines the optimal execution order for a chain of matrix multiplications with transpositions. The optimization
 * uses dynamic programming to minimize the number of computations in the runtime layer.
 */
public class RewriteMatrixMultChainOptimizationTransposeChin extends HopRewriteRule {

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
	 * Iterates through all HOPs in the DAG to find chains that need to be optimized.
	 */
	private void ruleOptimizeMMChains(Hop hop, ProgramRewriteStatus state) {
		if(!hop.isVisited()) {
			if(HopRewriteUtils.isMatrixMultiply(hop) && !((AggBinaryOp) hop).hasLeftPMInput() ||
				HopRewriteUtils.isTransposeOperation(hop)) {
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
			LOG.trace("TMM Chain Optimization for HOP: (" + hop.getClass().getSimpleName() + ", " + hop.getHopID()
				+ ", " + hop.getName() + ")");
		}

		// identify the matrix multiplication chain
		ArrayList<Hop> mmOperators = new ArrayList<>();
		ArrayList<Hop> tOperators = new ArrayList<>();
		ArrayList<Hop> mmChain = new ArrayList<>();
		ArrayList<Boolean> tFlags = new ArrayList<>();
		mmChain.add(hop);
		tFlags.add(false);

		// iterate over the DAG and expand matrix multiplications while pushing down or eliminating transpositions when
		// possible
		int mmChainIndex = 0;
		while(mmChainIndex < mmChain.size()) {
			boolean expandableMM = false;
			Hop h = mmChain.get(mmChainIndex);

			while(HopRewriteUtils.isTransposeOperation(h) && !h.isVisited() &&
				!(h.getParent().size() > 1 || inputCount(h.getParent().get(0), h) > 1)) {
				// invert transposition flag
				tOperators.add(h);
				h.setVisited();
				tFlags.set(mmChainIndex, !tFlags.get(mmChainIndex));
				h = h.getInput(0);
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

				mmOperators.add(h);
				Hop l = h.getInput(0);
				Hop r = h.getInput(1);

				boolean isTransposed = tFlags.get(mmChainIndex);
				if(isTransposed) {
					Hop temp = l;
					l = r;
					r = temp;
				}

				// expand
				mmChain.set(mmChainIndex, l);
				mmChain.add(mmChainIndex + 1, r);
				tFlags.set(mmChainIndex, isTransposed);
				tFlags.add(mmChainIndex + 1, isTransposed);
			}
		}

		if(LOG.isTraceEnabled()) {
			LOG.trace("Identified TMM Chain: ");
			for(Hop h : mmChain) {
				logTraceHop(h, 1);
			}
		}

		if(mmChain.size() == 2 && !tFlags.get(0) && !tFlags.get(1)) {
			// no optimization needed
			Hop mm = mmOperators.get(0);
			if(!mm.equals(hop)) {
				Hop parent = hop.getParent().get(0);
				HopRewriteUtils.replaceChildReference(parent, hop, mm);
			}
			HopRewriteUtils.replaceChildReference(mm, mm.getInput(0), mmChain.get(0));
			HopRewriteUtils.replaceChildReference(mm, mm.getInput(1), mmChain.get(1));
			return mm;
		}

		if(mmChain.size() > 1)
			return optimizeMMChain(hop, mmChain, mmOperators, tOperators, tFlags, state);

		// size 1
		if(tFlags.get(0)) {
			Hop t = tOperators.get(0);
			if(!t.equals(hop)) {
				Hop parent = hop.getParent().get(0);
				HopRewriteUtils.replaceChildReference(parent, hop, t);
			}
			HopRewriteUtils.replaceChildReference(t, t.getInput(0), mmChain.get(0));
			return t;
		}
		else {
			Hop h = mmChain.get(0);
			if(!h.equals(hop)) {
				Hop parent = hop.getParent().get(0);
				HopRewriteUtils.replaceChildReference(parent, hop, h);
			}
			return h;
		}
	}

	/**
	 * Clears the links within the chain, optimizes it using dynamic programming, and relinks the hops according to the
	 * optimal order.
	 */
	protected Hop optimizeMMChain(Hop hop, ArrayList<Hop> mmChain, ArrayList<Hop> mmOperators,
		ArrayList<Hop> tOperators, ArrayList<Boolean> tFlags, ProgramRewriteStatus state) {

		double[] dimsArray = new double[mmChain.size() + 1];
		boolean[] transposeFlags = new boolean[tFlags.size()];
		for(int i = 0; i < tFlags.size(); i++) {
			transposeFlags[i] = tFlags.get(i);
		}

		boolean dimsKnown = getDimsArray(hop, mmChain, dimsArray, transposeFlags);

		if(dimsKnown) {
			// clear the links between hops within the identified chain
			clearLinksWithinChain(hop, mmOperators, tOperators);

			int size = applyChinsSufficientCondition(mmChain, mmOperators, dimsArray, transposeFlags);

			// find the optimal order using dynamic programming
			DPTables dpTables = mmChainDP(dimsArray, transposeFlags, size);

			if(LOG.isTraceEnabled()) {
				LOG.trace("Optimal TMM Chain: ");
			}

			// relink the hops
			boolean globalT = dpTables.transpositionTable[(size - 1) * 2];
			int tableIdx = globalT ? 1 : 0;

			Hop parent = hop.getParent().get(0);
			Hop root = mmChainRelinkHops(0, size - 1, mmChain, mmOperators, tOperators, new MutableInt(size - 2),
				new MutableInt(tOperators.size() - 1), dpTables.splitTable, dpTables.transpositionTable, 1, tableIdx,
				globalT, true, size);

			if(!root.equals(hop))
				HopRewriteUtils.replaceChildReference(parent, hop, root);

			return root;
		}
		return hop;
	}

	/**
	 * Applies a sufficient condition proposed by Chin to identify matrix multiplications that are guaranteed to occur
	 * in an optimal computation order, reducing the search space for dynamic programming. Based on: Francis Y. Chin,
	 * "An O(n) Algorithm for Determining a Near-Optimal Computation Order of Matrix Chain Products", Communications of
	 * the ACM, Vol. 21, No. 7, July 1978, pp. 544-549.
	 */
	protected int applyChinsSufficientCondition(ArrayList<Hop> mmChain, ArrayList<Hop> mmOperators, double[] dimsArray,
		boolean[] transposeFlags) {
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
				transposeFlags[size] = transposeFlags[k];
				dimsArray[size + 1] = dimsArray[k + 1];
			}
			size++;

			while(size >= 2 && transposeFlags[size - 2] == transposeFlags[size - 1]) {
				long a = (long) dimsArray[size - 2];
				long b = (long) dimsArray[size - 1];
				long c = (long) dimsArray[size];

				if(!(minDim * b * (a + c) > a * c * (minDim + b)))
					break;

				Hop l = mmChain.get(size - 2);
				Hop r = mmChain.get(size - 1);
				if(transposeFlags[size - 2]) {
					Hop temp = l;
					l = r;
					r = temp;
				}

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
	 * Core method for performing dynamic programming on a given array of matrix dimensions and transpose information.
	 * Extended from: Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest, Clifford Stein Introduction to
	 * Algorithms, Third Edition, MIT Press, page 395.
	 */
	private static DPTables mmChainDP(double[] dimArray, boolean[] transposeFlags, int size) {
		// (i * n + j) * 2 + t
		double[] costTable = new double[2 * size * size];
		int[] splitTable = new int[2 * size * size];
		boolean[] transpositionTable = new boolean[2 * size * size];

		// init base costs
		for(int i = 0; i < size; i++) {
			int idx = (i * size + i) * 2;
			double costT = dimArray[i] * dimArray[i + 1];
			if(transposeFlags[i]) {
				costTable[idx] = costT;
				transpositionTable[idx] = true;
			}
			else {
				costTable[idx + 1] = costT;
				transpositionTable[idx + 1] = true;
			}
		}

		Arrays.fill(splitTable, -1);

		// compute optimal cost and split for increasing chain lengths
		for(int l = 2; l <= size; l++) {
			for(int i = 0; i < size - l + 1; i++) {
				int j = i + l - 1;

				int idx = (i * size + j) * 2;
				// find min cost for subchain (i,j)
				costTable[idx] = Double.MAX_VALUE;
				costTable[idx + 1] = Double.MAX_VALUE;

				for(int k = i; k <= j - 1; k++) {
					// mult cost for split index k
					double costM = dimArray[i] * dimArray[k + 1] * dimArray[j + 1];
					int idxL = (i * size + k) * 2;
					int idxR = ((k + 1) * size + j) * 2;
					// calculate cost for both original and transposed subchain
					for(int t = 0; t < 2; t++) {
						double cost = costTable[idxL + t] + costTable[idxR + t] + costM;
						if(cost < costTable[idx + t]) {
							costTable[idx + t] = cost;
							splitTable[idx + t] = k;
						}
					}
				}

				// check if adding a global transposition to the other problem improves the cost
				double costT = dimArray[i] * dimArray[j + 1];
				for(int t = 0; t < 2; t++) {
					int o = 1 - t;
					double costOther = costTable[idx + o] + costT;
					if(costOther < costTable[idx + t]) {
						costTable[idx + t] = costOther;
						transpositionTable[idx + t] = true;
					}
				}
			}
		}
		return new DPTables(splitTable, transpositionTable);
	}

	/**
	 * Relinks the hops according to the optimal matrix multiplication order
	 *
	 * @param mmChain               basic operands in the matrix multiplication chain
	 * @param mmOperators           Hops that store the intermediate results in the chain <strong>For example:</strong>
	 *                              A = B %*% (C %*% D), mmChain contains three hops (B, C, D), while mmOperators
	 *                              contains two hops (one for each matrix multiplication)
	 * @param tOperators            transpose operators
	 * @param mmIdx                 index of the next intermediate operator in mmOperators
	 * @param tIdx                  index of the next intermediate operator in tOperators
	 * @param i                     start index of the current subchain
	 * @param j                     end index of the current subchain
	 * @param splitTable            optimal split indices for each subchain
	 * @param transpositionTable    global transposition information for each subchain
	 * @param level                 current recursion level
	 * @param tableIdx              DP table index for the original or transposed problem
	 * @param insertTransposition   transposition hop needs to be inserted between h and its parent
	 * @param evenNumTranspositions number of transpositions between the root and h (determines the input order of h)
	 */
	protected final Hop mmChainRelinkHops(int i, int j, ArrayList<Hop> mmChain, ArrayList<Hop> mmOperators,
		ArrayList<Hop> tOperators, MutableInt mmIdx, MutableInt tIdx, int[] splitTable, boolean[] transpositionTable, int level,
		int tableIdx, boolean insertTransposition, boolean evenNumTranspositions, int size) {

		// single matrix: end of recursion
		if(i == j) {
			Hop h = mmChain.get(i);
			if(insertTransposition)
				h = addTransposition(h, tOperators, tIdx);
			if(LOG.isTraceEnabled())
				logTraceHop(h, level);
			return h;
		}

		if(LOG.isTraceEnabled()) {
			String offset = Explain.getIdentation(level);
			String tStr = insertTransposition ? "t" : "";
			LOG.trace(offset + tStr + "(");
		}

		if(insertTransposition) {
			evenNumTranspositions = !evenNumTranspositions;
		}

		int idx = (i * size + j) * 2 + tableIdx;
		int k = splitTable[idx];

		int idxL = (i * size + k) * 2 + tableIdx;
		int idxR = ((k + 1) * size + j) * 2 + tableIdx;
		boolean insertTranspositionL = transpositionTable[idxL];
		boolean insertTranspositionR = transpositionTable[idxR];

		int tableIdxOther = tableIdx == 0 ? 1 : 0;
		int tableIdxL = insertTranspositionL ? tableIdxOther : tableIdx;
		int tableIdxR = insertTranspositionR ? tableIdxOther : tableIdx;

		Hop l = mmChainRelinkHops(i, k, mmChain, mmOperators, tOperators, mmIdx, tIdx, splitTable, transpositionTable, level + 1,
			tableIdxL, insertTranspositionL, evenNumTranspositions, size);
		Hop r = mmChainRelinkHops(k + 1, j, mmChain, mmOperators, tOperators, mmIdx, tIdx, splitTable, transpositionTable, level + 1,
			tableIdxR, insertTranspositionR, evenNumTranspositions, size);

		if(!evenNumTranspositions) {
			Hop temp = l;
			l = r;
			r = temp;
		}

		Hop h = addMatrixMultiplication(l, r, mmOperators, mmIdx);
		if(insertTransposition) {
			h = addTransposition(h, tOperators, tIdx);
		}

		if(LOG.isTraceEnabled()) {
			String offset = Explain.getIdentation(level);
			LOG.trace(offset + ")");
		}

		return h;
	}

	/**
	 * Clears the input and parent links for hops in mmChain.
	 */
	protected static void clearLinksWithinChain(Hop hop, ArrayList<Hop> mmOperators, ArrayList<Hop> tOperators) {
		for(int i = 0; i < mmOperators.size(); i++) {
			Hop op = mmOperators.get(i);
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

		for(int i = 0; i < tOperators.size(); i++) {
			Hop op = tOperators.get(i);
			if(op.getInput().size() != 1 || (i > 0 && op.getParent().size() > 1)) {
				throw new HopsException(
					hop.printErrorLocation() + "Unexpected error while applying optimization on matrix-mult chain. \n");
			}
			Hop input1 = op.getInput(0);
			op.getInput().clear();
			input1.getParent().remove(op);
		}
	}

	/**
	 * Obtains all dimension information of the chain and constructs the dimArray. If all dimensions are known, it
	 * returns true; otherwise, the mmchain rewrite should be ended without modifications.
	 */
	protected static boolean getDimsArray(Hop hop, ArrayList<Hop> chain, double[] dimsArray, boolean[] transposeFlags) {
		for(int i = 0; i < chain.size(); i++) {
			Hop h = chain.get(i);
			long d1 = h.getDim1();
			long d2 = h.getDim2();

			// unknown dim
			if(d1 <= 0 || d2 <= 0)
				return false;

			if(transposeFlags[i]) {
				long temp = d1;
				d1 = d2;
				d2 = temp;
			}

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

	private static Hop addTransposition(Hop h, ArrayList<Hop> tOperators, MutableInt tIdx) {
		Hop t;
		int idx = tIdx.intValue();
		if(idx >= 0) {
			t = tOperators.get(idx);
			HopRewriteUtils.addChildReference(t, h);
			t.refreshSizeInformation();
			tIdx.decrement();
		}
		else
			t = HopRewriteUtils.createTranspose(h);
		t.setVisited();
		return t;
	}

	private static Hop addMatrixMultiplication(Hop l, Hop r, ArrayList<Hop> mmOperators, MutableInt mmIdx) {
		int idx = mmIdx.intValue();
		Hop mm = mmOperators.get(idx);
		HopRewriteUtils.addChildReference(mm, l);
		HopRewriteUtils.addChildReference(mm, r);
		mm.refreshSizeInformation();
		mm.setVisited();
		mmIdx.decrement();
		return mm;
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

	private static class DPTables {
		int[] splitTable;
		boolean[] transpositionTable;
		DPTables(int[] splitTable, boolean[] transpositionTable){
			this.splitTable = splitTable;
			this.transpositionTable = transpositionTable;
		}
	}

	private static void logTraceHop(Hop hop, int level) {
		String offset = Explain.getIdentation(level);
		if(HopRewriteUtils.isTransposeOperation(hop) && HopRewriteUtils.isMatrixMultiply(hop.getInput(0))) {
			LOG.trace(offset + "t(");
			logTraceHop(hop.getInput(0).getInput(0), level + 1);
			logTraceHop(hop.getInput(0).getInput(1), level + 1);
			LOG.trace(offset + ")");
		}
		else if(HopRewriteUtils.isMatrixMultiply(hop)) {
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
