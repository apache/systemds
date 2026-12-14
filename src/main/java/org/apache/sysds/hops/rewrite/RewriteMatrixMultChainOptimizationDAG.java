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

import java.util.Arrays;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;

import org.apache.commons.lang3.mutable.MutableInt;
import org.apache.sysds.hops.AggBinaryOp;
import org.apache.sysds.hops.Hop;
import org.apache.sysds.hops.HopsException;
import org.apache.sysds.runtime.compress.utils.IntArrayList;
import org.apache.sysds.runtime.util.CollectionUtils;
import org.apache.sysds.utils.Explain;

/**
 * Determines the optimal execution DAG for a chain of matrix multiplications, including the optimization of shared
 * intermediate results. Dynamic programming is used to minimize the total number of computations performed at runtime.
 */
public class RewriteMatrixMultChainOptimizationDAG extends HopRewriteRule {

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
			if(HopRewriteUtils.isMatrixMultiply(hop) && !((AggBinaryOp) hop).hasLeftPMInput() && !hop.isVisited()) {
				// expand and optimize the chain with hop as root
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

		ArrayList<Hop> mmChain = new ArrayList<>();
		ArrayList<Hop> mmOperators = new ArrayList<>();

		HashMap<Hop, ArrayList<Hop>> mmSubChains = new HashMap<>();
		HashMap<Hop, ArrayList<Hop>> mmSubOperators = new HashMap<>();

		prepMMChainWithMultipleParents(hop, mmChain, mmOperators, mmSubChains, mmSubOperators, false);

		if(LOG.isTraceEnabled()) {
			LOG.trace("Identified MM Chain: ");
			for(Hop h : mmChain) {
				logTraceHop(h, 1);
			}
		}

		if(mmChain.size() != 2)
			return optimizeMMChain(hop, mmChain, mmOperators, state);

		return hop;
	}

	/**
	 * Expands the DAG into a chain, including nodes with multiple parent.
	 */
	private void prepMMChainWithMultipleParents(Hop hop, ArrayList<Hop> mmChain, ArrayList<Hop> mmOperators,
		HashMap<Hop, ArrayList<Hop>> mmSubChains, HashMap<Hop, ArrayList<Hop>> mmSubOperators, boolean isSub) {

		ArrayList<Hop> chain;
		ArrayList<Hop> operators;
		List<Hop> tempList;

		if(!isSub) {
			chain = mmChain;
			operators = mmOperators;
		}
		else {
			chain = new ArrayList<>();
			operators = new ArrayList<>();
		}

		operators.add(hop);
		chain.addAll(hop.getInput());

		// iterate over the chain and expand matrix multiplications
		int idx = 0;
		while(idx < chain.size()) {

			Hop h = chain.get(idx);
			boolean expandable = HopRewriteUtils.isMatrixMultiply(h);
			boolean visited = h.isVisited();

			if(!expandable) {
				idx += 1;
				h.setVisited();
				continue;
			}

			boolean multipleParents = h.getParent().size() > 1 || inputCount(h.getParent().get(0), h) > 1;
			if(multipleParents) {
				if(!visited) {
					// if not visited, sub chain of h still needs to be expanded
					prepMMChainWithMultipleParents(h, mmChain, mmOperators, mmSubChains, mmSubOperators, true);
					// add subOperators to current chain, only added once
					ArrayList<Hop> subOperators = mmSubOperators.get(h);
					operators.addAll(subOperators);
				}

				// get sub chain hops and add them to current chain
				ArrayList<Hop> subChain = mmSubChains.get(h);

				chain.set(idx, subChain.get(0));
				for(int i = 1; i < subChain.size(); i++) {
					chain.add(idx + i, subChain.get(i));
				}

				idx += subChain.size();
			}
			else {
				// expand mm with single parent
				tempList = chain.get(idx).getInput();
				if(tempList.size() != 2) {
					throw new HopsException(hop.printErrorLocation()
						+ "Hops::rule_OptimizeMMChain(): AggBinary must have exactly two inputs.");
				}
				operators.add(chain.get(idx));
				chain.set(idx, tempList.get(0));
				chain.add(idx + 1, tempList.get(1));
			}

			h.setVisited();
		}

		if(isSub) {
			mmSubChains.put(hop, chain);
			mmSubOperators.put(hop, operators);
		}
	}

	private static int inputCount(Hop p, Hop h) {
		return CollectionUtils.cardinality(h, p.getInput());
	}

	/**
	 * Clears the links within the chain, finds reuse candidates, optimizes different tables using dynamic programming,
	 * and relinks the hops according to split table of the optimal config.
	 */
	protected Hop optimizeMMChain(Hop hop, ArrayList<Hop> mmChain, ArrayList<Hop> mmOperators,
		ProgramRewriteStatus state) {
		// construct dim arrays for the following dynamic programming optimization
		double[] dimsArray = new double[mmChain.size() + 1];
		boolean dimsKnown = getDimsArray(hop, mmChain, dimsArray);

		if(dimsKnown) {
			// clear the links between hops within the identified chain
			clearLinksWithinChain(hop, mmOperators);

			int size = mmChain.size();

			// init and calc original dynamic programming table
			Config original = new Config(new BitSet(), size, dimsArray);
			Config opt = original;

			// sorted candidates by length, index corresponds to the id
			Candidate[] candidates = prepareCandidates(mmChain, original);
			int numCandidates = candidates.length;

			if(numCandidates > 0) {
				// find the optimal config, with each cost computed using dynamic programming
				opt = findOptimalConfig(candidates, numCandidates, opt);
			}

			if(LOG.isTraceEnabled())
				LOG.trace("Optimal MM Chain: ");

			Hop oldRoot = mmOperators.get(0);
			Hop parent = oldRoot.getParent().get(0);

			// relink the hops
			HashMap<Integer, Hop> linkedCandidates = new HashMap<>();
			Hop root = mmChainRelinkHops(0, size - 1, mmChain, mmOperators, new MutableInt(mmOperators.size() - 1),
				opt.getSplitTable(), opt.getCandidateTable(), linkedCandidates, size, 1);

			HopRewriteUtils.replaceChildReference(parent, oldRoot, root);

			return root;
		}
		return hop;
	}

	/**
	 * Obtains all dimension information of the chain and constructs the dimArray. If all dimensions are known, it
	 * returns true; otherwise, the rewrite should terminate without modifications.
	 */
	protected static boolean getDimsArray(Hop hop, List<Hop> chain, double[] dimsArray) {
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

	/**
	 * Clears the input and parent links for hops in mmChain.
	 */
	protected static void clearLinksWithinChain(Hop hop, List<Hop> operators) {
		for(Hop op : operators) {
			if(op.getInput().size() != 2) {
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
	 * Finds all candidates and conflicts and sorts them in ascending order by their length.
	 */
	private Candidate[] prepareCandidates(List<Hop> mmChain, Config original) {
		// map each distinct hop to an id
		HashMap<Hop, Integer> hopIds = new HashMap<>();
		int[] chainIds = new int[mmChain.size()];
		for(int i = 0; i < mmChain.size(); i++) {
			Hop h = mmChain.get(i);
			Integer id = hopIds.get(h);
			if(id == null) {
				int newId = hopIds.size();
				hopIds.put(h, newId);
				chainIds[i] = newId;
			}
			else {
				chainIds[i] = id;
			}
		}

		// all hops distinct, no reuse possible
		if(hopIds.size() == chainIds.length)
			return new Candidate[0];

		int[] suffixArray = getSuffixArray(chainIds);
		int[] lcp = getLCPArray(chainIds, suffixArray); // longest common prefix

		// unsorted candidates
		ArrayList<Candidate> candidateList = constructCandidatesAndAddConflicts(chainIds, suffixArray, lcp, original);

		// no reuse candidates
		if(candidateList.isEmpty())
			return new Candidate[0];

		// sort candidates in ascending order by length and assign ids
		candidateList.sort(Comparator.comparingDouble(Candidate::getChainLength));

		Candidate[] candidates = candidateList.toArray(new Candidate[0]);
		for(int id = 0; id < candidates.length; id++) {
			candidates[id].setId(id);
		}

		// construct conflict masks
		for(Candidate c : candidates) {
			BitSet conflictMask = new BitSet();
			for(Candidate conflict : c.getConflicts()) {
				int cId = conflict.getId();
				if(cId < 0)
					continue;
				conflictMask.set(cId);
			}
			c.setConflictMask(conflictMask);
		}

		return candidates;
	}

	/**
	 * Finds the optimal config. Each config corresponds to a combination of reuse candidates.
	 */
	private Config findOptimalConfig(Candidate[] candidates, int numCandidates, Config original) {
		// each tId corresponds to the considered reuse candidates for that config
		BitSet tId = new BitSet(numCandidates);
		// missing corresponds to all candidates that still need to be added to the current config tId
		BitSet missing = new BitSet(numCandidates);
		// blocked corresponds to all conflicting candidates for the current config
		BitSet blocked = new BitSet(numCandidates);

		return checkNextConfig(numCandidates, candidates, original, original, tId, missing, blocked, 0, 0);
	}

	/**
	 * Iterates all potential configs and calculates the cost of the next config, if opt improvement possible. Each
	 * config is built upon a base configuration. Configs with conflicting candidates are skipped.
	 */
	private Config checkNextConfig(int numCandidates, Candidate[] candidates, Config base, Config opt, BitSet tId,
		BitSet missing, BitSet blocked, int startIndex, double missingSavings) {

		double baseCost = base.getTotalCost();

		// add next candidate
		for(int i = startIndex; i < numCandidates; i++) {

			if(blocked.get(i))
				continue; // conflict

			tId.set(i);
			missing.set(i);

			BitSet oldBlocked = (BitSet) blocked.clone();

			Candidate c = candidates[i];
			BitSet conflictMask = c.getConflictMask();
			blocked.or(conflictMask);
			blocked.set(i);

			double optCost = opt.getTotalCost();
			// add maxSavings of candidate to previous maxSaving
			double maxSavings = missingSavings + (c.getMaxNonOverlapCount() - 1) * base.getCandidateCost(c);

			if(optCost > baseCost - maxSavings) {
				// potential improvement
				BitSet tIdCopy = (BitSet) tId.clone();
				Config config = new Config(tIdCopy, base);

				int start = missing.nextSetBit(0);
				int prevLen = candidates[start].getChainLength();
				for(int missingIdx = start; missingIdx >= 0; missingIdx = missing.nextSetBit(missingIdx + 1)) {
					Candidate curr = candidates[missingIdx];
					int currLen = curr.getChainLength();
					if(prevLen != currLen) {
						// recalculate cost table up to currLen (incl)
						config.calculate(currLen);
						prevLen = currLen;
					}
					config.forceCandidateCalculation(curr);
				}

				// recalculate remaining cost table
				config.calculate();
				double configCost = config.getTotalCost();
				if(LOG.isTraceEnabled())
					LOG.trace("Optimal cost, tId " + tId + ", total cost " + configCost);

				if(config.getTotalCost() < optCost)
					opt = config;

				opt = checkNextConfig(numCandidates, candidates, config, opt, tId, new BitSet(), blocked, i + 1, 0);
			}
			else {
				// no improvement possible
				if(LOG.isTraceEnabled())
					LOG.trace("Pruned tId " + tId);
				opt = checkNextConfig(numCandidates, candidates, base, opt, tId, missing, blocked, i + 1, maxSavings);
			}

			blocked = oldBlocked;
			missing.clear(i);
			tId.clear(i);
		}
		return opt;
	}

	/**
	 * Relinks the hops according to the split table of the optimal config.
	 * 
	 * @param i                array index i
	 * @param j                array index j
	 * @param mmChain          basic operands in the entire matrix multiplication chain.
	 * @param mmOperators      Hops that store the intermediate results in the chain. For example: A = B %*% (C %*% D)
	 *                         there will be three Hops in mmChain (B,C,D), and two Hops in mmOperators (one for each
	 *                         %*%).
	 * @param mmIdx            index of the next intermediate operator in mmOperators
	 * @param splitTable       splitTable of the optimal config
	 * @param candidateTable   candidateTable of the optimal config
	 * @param linkedCandidates map of already linked candidates
	 * @param level            log level
	 */
	protected final Hop mmChainRelinkHops(int i, int j, ArrayList<Hop> mmChain, ArrayList<Hop> mmOperators,
		MutableInt mmIdx, int[] splitTable, int[] candidateTable, HashMap<Integer, Hop> linkedCandidates, int size,
		int level) {

		// single matrix: end of recursion
		if(i == j) {
			Hop h = mmChain.get(i);
			if(LOG.isTraceEnabled())
				logTraceHop(h, level);
			return h;
		}

		int idx = i * size + j;
		int cId = candidateTable[idx];

		if(cId >= 0 && linkedCandidates.containsKey(cId)) {
			// candidate is already linked
			Hop candidate = linkedCandidates.get(cId);
			if(LOG.isTraceEnabled()) {
				logTraceReuse(candidate, level);
			}
			return candidate;
		}

		if(LOG.isTraceEnabled()) {
			String offset = Explain.getIdentation(level);
			LOG.trace(offset + "(");
		}

		int k = splitTable[idx];
		Hop l = mmChainRelinkHops(i, k, mmChain, mmOperators, mmIdx, splitTable, candidateTable, linkedCandidates, size,
			level + 1);
		Hop r = mmChainRelinkHops(k + 1, j, mmChain, mmOperators, mmIdx, splitTable, candidateTable, linkedCandidates,
			size, level + 1);

		Hop h = addMatrixMultiplication(l, r, mmOperators, mmIdx);
		if(cId >= 0)
			linkedCandidates.put(cId, h);

		if(LOG.isTraceEnabled()) {
			String offset = Explain.getIdentation(level);
			LOG.trace(offset + ")");
		}

		return h;
	}

	private static Hop addMatrixMultiplication(Hop l, Hop r, ArrayList<Hop> mmOperators, MutableInt mmIdx) {
		Hop mm;
		int idx = mmIdx.intValue();
		if(idx >= 0) {
			// reuse operators of chain
			mm = mmOperators.get(idx);
			HopRewriteUtils.addChildReference(mm, l);
			HopRewriteUtils.addChildReference(mm, r);
			mm.refreshSizeInformation();
			mmIdx.decrement();
		}
		else {
			mm = HopRewriteUtils.createMatrixMultiply(l, r);
		}
		mm.setVisited();
		return mm;
	}

	private int[] getSuffixArray(int[] chainIds) {
		int n = chainIds.length;
		Integer[] res = new Integer[n];

		for(int i = 0; i < n; i++) {
			res[i] = i;
		}

		// sort suffix
		Arrays.sort(res, (i, j) -> {
			int len1 = n - i;
			int len2 = n - j;
			int minLen = Math.min(len1, len2);

			for(int k = 0; k < minLen; k++) {
				int cmp = Integer.compare(chainIds[i + k], chainIds[j + k]);
				if(cmp != 0)
					return cmp;
			}
			return Integer.compare(len1, len2);
		});

		int[] suffixArray = new int[res.length];
		for(int i = 0; i < res.length; i++)
			suffixArray[i] = res[i];

		return suffixArray;
	}

	private int[] getLCPArray(int[] chainIds, int[] suffixArray) {
		int n = chainIds.length;
		int[] lcp = new int[n - 1];

		for(int i = 0; i < n - 1; i++) {
			// start idx sub array
			int idx1 = suffixArray[i];
			int idx2 = suffixArray[i + 1];

			// calc longest common prefix
			int maxLen = Math.min(n - idx1, n - idx2);
			int count = 0;
			while(count < maxLen && chainIds[idx1 + count] == chainIds[idx2 + count]) {
				count++;
			}
			lcp[i] = count;
		}

		return lcp;
	}

	/**
	 * Constructs all candidates and adds conflicts to prune the search space.
	 */
	private ArrayList<Candidate> constructCandidatesAndAddConflicts(int[] chainIds, int[] suffixArray, int[] lcp,
		Config original) {

		HashMap<String, Candidate> candidates = new HashMap<>();
		Candidate[] subClusterReps = constructCandidatesAndSubClusters(candidates, suffixArray, lcp, chainIds);

		if(candidates.isEmpty()) {
			return new ArrayList<>();
		}

		// maps each pos and len to its corresponding candidate
		// candAt[pos][len]
		int size = chainIds.length;
		Candidate[][] candAt = new Candidate[size][];

		double[] cost = original.getCostTable();
		for(Candidate c : candidates.values()) {
			int idx = c.getRepIdx();
			int len = c.getChainLength();
			// assign cost to candidate
			c.setCost(cost[idx * size + idx + len - 1]);
			// all indices found, sort for later
			c.sortIndices();
			IntArrayList indices = c.getIndices();
			for(int i = 0; i < indices.size(); i++) {
				int pos = indices.get(i);
				if(candAt[pos] == null) {
					candAt[pos] = new Candidate[size - pos + 1];
				}
				candAt[pos][len] = c;
			}
		}

		// longest sub cluster first
		Arrays.sort(subClusterReps, Comparator.comparingInt(Candidate::getChainLength).reversed());
		// clusters sorted by length
		ArrayList<Candidate> clusterRep = constructClusters(candAt, subClusterReps, chainIds);

		// add all conflicts
		addConflictsSameCluster(clusterRep, candAt);
		addSingleOverlapConflicts(candAt, size);

		removeSelfConflictingCandidates(candidates);

		return new ArrayList<>(candidates.values());
	}

	private Candidate[] constructCandidatesAndSubClusters(HashMap<String, Candidate> candidates, int[] suffixArray,
		int[] lcp, int[] chainIds) {

		// curr sub cluster from 2 to scLen (incl), maps len to candidate
		HashMap<Integer, Candidate> sc = new HashMap<>();
		// largest candidate of each sub cluster
		LinkedHashSet<Candidate> subClusterRep = new LinkedHashSet<>();

		int scLen = 0;
		for(int i = lcp.length - 1; i >= 0; i--) {
			if(lcp[i] >= 2) {
				// start of candidate
				int idx = suffixArray[i];

				if(scLen == 0) {
					// new sub cluster
					scLen = lcp[i];
					int idx2 = suffixArray[i + 1];
					createOrUpdateCandidates(candidates, sc, subClusterRep, chainIds, idx, idx2, 2, scLen);
				}
				else if(lcp[i] == scLen) {
					// same sub cluster
					for(int l = 2; l <= scLen; l++) {
						Candidate c = sc.get(l);
						c.addIndex(idx);
					}
				}
				else if(lcp[i] > scLen) {
					// larger sub cluster, prev nested
					int nestedLen = scLen;
					for(int l = 2; l <= nestedLen; l++) {
						Candidate c = sc.get(l);
						c.addIndex(idx);
					}
					// new part sub cluster
					scLen = lcp[i];
					int idx2 = suffixArray[i + 1];
					createOrUpdateCandidates(candidates, sc, subClusterRep, chainIds, idx, idx2, nestedLen + 1, scLen);
				}
				else {
					// smaller sub cluster
					scLen = lcp[i];
					// add indices
					for(int l = 2; l <= scLen; l++) {
						Candidate c = sc.get(l);
						c.addIndex(idx);
						if(l == scLen) {
							subClusterRep.add(c);
						}
					}
				}
			}
			else {
				scLen = 0;
			}
		}
		return subClusterRep.toArray(Candidate[]::new);
	}

	private void createOrUpdateCandidates(HashMap<String, Candidate> candidates, HashMap<Integer, Candidate> sc,
		LinkedHashSet<Candidate> subClusterRep, int[] chainIds, int idx, int idx2, int start, int stop) {
		// create keys for all candidates
		String[] keys = getKeys(chainIds, idx, start, stop);
		// add new indices to existing candidate or create new candidate
		boolean found = true;
		for(int l = start; l <= stop; l++) {
			Candidate c;
			String candidateKey = keys[l];
			if(found && candidates.containsKey(candidateKey)) {
				c = candidates.get(candidateKey);
				c.addIndex(idx2);
				c.addIndex(idx);
			}
			else {
				found = false;
				c = new Candidate(candidateKey, l, idx);
				c.addIndex(idx2);
				candidates.put(candidateKey, c);
			}
			sc.put(l, c);

			if(l == stop) {
				subClusterRep.add(c);
			}
		}
	}

	private String[] getKeys(int[] chainIds, int idx, int start, int stop) {
		// map all candidates of sub cluster to their unique key
		String[] keys = new String[stop + 1];
		StringBuilder sb = new StringBuilder();
		sb.append(chainIds[idx]);
		for(int l = 2; l <= stop; l++) {
			sb.append('_').append(chainIds[idx + l - 1]);
			if(l >= start)
				keys[l] = sb.toString();
		}
		return keys;
	}

	/**
	 * Constructs clusters and adds clusterIds to candidates.
	 */
	private ArrayList<Candidate> constructClusters(Candidate[][] candAt, Candidate[] sortedSubClusters,
		int[] chainIds) {
		// sc can occur in multiple clusters
		HashMap<Candidate, HashSet<Integer>> clusterIds = new HashMap<>();
		// largest candidate of cluster
		ArrayList<Candidate> clusterRep = new ArrayList<>();

		int clusterId = 0;
		HashSet<Integer> ids = new HashSet<>();
		ids.add(clusterId);
		clusterId++;

		// new cluster
		Candidate sc = sortedSubClusters[0];
		clusterIds.put(sc, ids);
		addClusterIdsToCandidates(sc, candAt, ids);
		clusterRep.add(sc);

		// iterate sub clusters by length
		for(int i = 1; i < sortedSubClusters.length; i++) {
			// sub cluster
			Candidate c1 = sortedSubClusters[i];
			int start1 = c1.getRepIdx();
			int len1 = c1.getChainLength();
			int end1 = start1 + len1 - 1;

			HashSet<Integer> foundClusterIds = new HashSet<>();
			// check already found clusters
			for(Candidate c2 : clusterIds.keySet()) {
				// cluster
				int start2 = c2.getRepIdx();
				int len2 = c2.getChainLength();
				int end2 = start2 + len2 - 1;

				// len2 >= len1, check if c1 contained in c2
				// often match at the end
				boolean isSubChain = false;
				nextStart:
				for(int j = 0; j <= len2 - len1; j++) {
					isSubChain = true;
					for(int k = 0; k < len1; k++) {
						if(chainIds[end2 - j - k] != chainIds[end1 - k]) {
							isSubChain = false;
							continue nextStart;
						}
					}
					break; // is contained
				}

				if(isSubChain) {
					// found match
					ids = clusterIds.get(c2);
					foundClusterIds.addAll(ids);
				}
			}

			if(foundClusterIds.isEmpty()) {
				// new cluster found
				ids = new HashSet<>();
				ids.add(clusterId);
				clusterId++;

				clusterIds.put(c1, ids);
				addClusterIdsToCandidates(c1, candAt, ids);
				clusterRep.add(c1);
			}
			else {
				// check if sub cluster also exists on its own
				IntArrayList indices = c1.getIndices();
				int len = c1.getChainLength();
				int size = candAt.length;

				for(int idx = 0; idx < indices.size(); idx++) {
					int pos = indices.get(idx);

					if(pos > 0 && pos + len - 1 < size && candAt[pos - 1] != null && candAt[pos - 1][len + 1] != null ||
						pos + len < size && candAt[pos] != null && candAt[pos][len + 1] != null)
						continue;

					// exists on its own
					foundClusterIds.add(clusterId);
					clusterId++;
					clusterRep.add(c1);
					break;
				}

				clusterIds.put(c1, foundClusterIds);
				addClusterIdsToCandidates(c1, candAt, foundClusterIds);
			}
		}
		return clusterRep;
	}

	private void addClusterIdsToCandidates(Candidate subCluster, Candidate[][] candAt, HashSet<Integer> foundMatches) {
		int offset = subCluster.getRepIdx();
		int size = subCluster.getChainLength();
		for(int l = 2; l <= size; l++) {
			Candidate c = candAt[offset][l];
			c.addClusterIds(foundMatches);
		}
	}

	/**
	 * Add conflicts between candidates of the same cluster.
	 */
	private void addConflictsSameCluster(ArrayList<Candidate> clusterRep, Candidate[][] candAt) {
		for(Candidate cl : clusterRep) {
			int start = cl.getRepIdx();
			int len = cl.getChainLength();
			int end = start + len;

			// check if self conflicting
			for(int s1 = start; s1 <= end - 2; s1++) {
				for(int l = end - s1; l >= 2; l--) {
					Candidate c = candAt[s1][l];
					if(!isSelfConflicting(c))
						break; // smaller candidate cannot be self conflicting
					c.addConflict(c);
				}
			}

			// check for nested and overlapping conflicts
			for(int s1 = start; s1 <= end - 2; s1++) {
				for(int s2 = s1; s2 <= end - 2; s2++) {
					for(int l1 = 2; l1 <= end - s1; l1++) {
						if(s1 + l1 - 1 < s2)
							continue; // c1 ends before c2 starts

						Candidate c1 = candAt[s1][l1];
						if(c1.getConflicts().contains(c1))
							continue;

						// if same start: consider only shorter c2
						int maxL2 = (s1 == s2) ? l1 - 1 : end - s2;
						for(int l2 = 2; l2 <= maxL2; l2++) {
							Candidate c2 = candAt[s2][l2];
							if(c1.equals(c2) || c2.getConflicts().contains(c2))
								continue;

							// s1 <= s2 and s1 + l1 - 1 >= s2
							if(s1 + l1 >= s2 + l2) {
								// nested, c1 parent
								if(c2.getCount() <= 2) {
									c1.addConflict(c2);
									c2.addConflict(c1);
								}
							}
							else {
								// overlapping
								Candidate parent = candAt[s1][s2 + l2 - s1];
								if(c1.getCount() + c2.getCount() - parent.getCount() <= 3) {
									c1.addConflict(c2);
									c2.addConflict(c1);
								}
							}
						}
					}
				}
			}
		}
	}

	private static boolean isSelfConflicting(Candidate c) {
		// self conflicting if max non overlapping count is 1
		int len = c.getChainLength();
		IntArrayList indices = c.getIndices(); // sorted

		int maxCnt = 0;
		int n = indices.size();
		int next = Integer.MIN_VALUE;
		for(int i = 0; i < n; i++) {
			int idx = indices.get(i);
			if(idx >= next) {
				maxCnt++;
				next = idx + len;
			}
		}

		if(maxCnt < 2)
			return true;

		c.setCount(n);
		c.setMaxNonOverlapCount(maxCnt);
		return false;
	}

	/**
	 * Add conflicts between single overlapping candidates.
	 */
	private void addSingleOverlapConflicts(Candidate[][] candAt, int size) {
		for(int s1 = 0; s1 < size; s1++) {
			if(candAt[s1] == null)
				continue;
			for(int l1 = 2; l1 < candAt[s1].length; l1++) {
				Candidate c1 = candAt[s1][l1];

				if(c1 == null || c1.getConflicts().contains(c1))
					break;
				if(c1.count > 2)
					continue;

				for(int s2 = s1; s2 < size; s2++) {
					if(s1 + l1 - 1 < s2 || candAt[s2] == null)
						continue;

					for(int l2 = 2; l2 < candAt[s2].length; l2++) {
						Candidate c2 = candAt[s2][l2];

						if(c2 == null || c2.getConflicts().contains(c2))
							break;
						if(c2.count > 2)
							continue;

						// s1 <= s2 and s1 + l1 - 1 >= s2
						if(s1 + l1 < s2 + l2 && candAt[s1][s2 + l2 - s1] == null) {
							// overlapping
							c1.addConflict(c2);
							c2.addConflict(c1);
						}
					}
				}
			}
		}
	}

	private void removeSelfConflictingCandidates(HashMap<String, Candidate> candidates) {
		ArrayList<String> list = new ArrayList<>(candidates.keySet());
		for(String cStr : list) {
			Candidate c = candidates.get(cStr);
			HashSet<Candidate> conflicts = c.getConflicts();
			if(conflicts.contains(c)) {
				for(Candidate other : conflicts) {
					if(!other.equals(c))
						other.getConflicts().remove(c);
				}
				conflicts.clear();
				candidates.remove(cStr);
			}
		}
	}

	protected static class Config {

		private final BitSet tId;
		private final int size;
		private final double[] dimsArray;

		private final BitSet missing;
		private final BitSet addedCandidates;

		private double totalReuseCost;
		private final IntArrayList[] updates;

		private final double[] costTable;
		private final int[] splitTable;
		private final int[] candidateTable;

		public Config(BitSet tId, int size, double[] dimsArray) {
			this.tId = tId;
			this.size = size;
			this.dimsArray = dimsArray;

			this.missing = new BitSet();
			this.addedCandidates = new BitSet();
			this.totalReuseCost = 0;
			this.updates = null;

			this.costTable = new double[size * size];
			this.splitTable = new int[size * size];
			this.candidateTable = new int[size * size];

			Arrays.fill(splitTable, -1);
			Arrays.fill(candidateTable, -1);

			calculateOriginalTable();
		}

		public Config(BitSet tId, Config other) {
			this.tId = tId;
			this.size = other.getSize();
			this.dimsArray = other.getDimsArray();

			this.missing = (BitSet) tId.clone();
			this.missing.xor(other.getTableId());
			this.addedCandidates = new BitSet();

			this.totalReuseCost = other.getTotalReuseCost();
			this.updates = new IntArrayList[size + 1];

			this.costTable = new double[size * size];
			this.splitTable = new int[size * size];
			this.candidateTable = new int[size * size];

			double[] otherT = other.getCostTable();
			int[] otherS = other.getSplitTable();
			int[] otherC = other.getCandidateTable();

			System.arraycopy(otherT, 0, this.costTable, 0, size * size);
			System.arraycopy(otherS, 0, this.splitTable, 0, size * size);
			System.arraycopy(otherC, 0, this.candidateTable, 0, size * size);
		}

		public BitSet getTableId() {
			return tId;
		}

		public int getSize() {
			return size;
		}

		public double[] getDimsArray() {
			return dimsArray;
		}

		public double[] getCostTable() {
			return costTable;
		}

		public int[] getSplitTable() {
			return splitTable;
		}

		public int[] getCandidateTable() {
			return candidateTable;
		}

		public double getTotalReuseCost() {
			return totalReuseCost;
		}

		public double getTotalCost() {
			return totalReuseCost + costTable[size - 1];
		}

		public void forceCandidateCalculation(Candidate c) {
			int cId = c.getId();
			if(!missing.get(cId))
				throw new RuntimeException("forced wrong additional candidate");

			// keep track of added candidates
			addedCandidates.set(cId);

			IntArrayList indices = c.getIndices();

			int repIdx = c.getRepIdx();
			int len = c.getChainLength();

			double candidateCost = costTable[repIdx * size + repIdx + len - 1];
			this.totalReuseCost += candidateCost;

			for(int k = 0; k < indices.size(); k++) {
				int i = indices.get(k);
				int j = i + len - 1;
				int idx = i * size + j;
				costTable[idx] = 0;
				candidateTable[idx] = cId;
				// enqueue entries and split index that are affected by the changed cost
				addUpdates(i, j);
			}
		}

		public double getCandidateCost(Candidate c) {
			int repIdx = c.getRepIdx();
			int len = c.getChainLength();
			return costTable[repIdx * size + repIdx + len - 1];
		}

		/**
		 * Core method to perform dynamic programming on a given array of matrix dimensions. Adapted from: Thomas H.
		 * Cormen, CharlesE. Leiserson, Ronald L. Rivest, Clifford Stein Introduction to Algorithms, Third Edition, MIT
		 * Press, page 395.
		 */
		public void calculate(int maxLen) {
			if(tId.isEmpty()) {
				return;
			}

			for(int l = 2; l <= maxLen; l++) {
				IntArrayList updatesL = updates[l];
				if(updatesL == null)
					continue;

				updates[l] = null;
				boolean[] updated = null;

				for(int s = 0; s < updatesL.size(); s += 2) {
					int i = updatesL.get(s);
					int j = i + l - 1;
					int k = updatesL.get(s + 1);

					int idx = i * size + j;
					int idxL = i * size + k;
					int idxR = (k + 1) * size + j;

					double costM = dimsArray[i] * dimsArray[k + 1] * dimsArray[j + 1];
					double cost = costTable[idxL] + costTable[idxR] + costM;
					// check if reuse improves cost
					if(cost < costTable[idx]) {
						costTable[idx] = cost;
						splitTable[idx] = k;
						if(updated == null) {
							updated = new boolean[size];
						}
						if(!updated[i]) {
							// add entries and corresponding split index that are affected by the changed cost
							addUpdates(i, j);
							updated[i] = true;
						}
					}
				}
			}
		}

		public void calculate() {
			calculate(size);
		}

		private void addUpdates(int i, int j) {
			int len = j - i + 1;
			for(int k = j + 1, l = len + 1; k < size; k++, l++) {
				if(updates[l] == null)
					updates[l] = new IntArrayList();
				updates[l].appendValue(i); // i
				updates[l].appendValue(j); // new split
			}
			for(int k = i - 1, l = len + 1; k >= 0; k--, l++) {
				if(updates[l] == null)
					updates[l] = new IntArrayList();
				updates[l].appendValue(k); // i
				updates[l].appendValue(i - 1); // new split
			}
		}

		/**
		 * Core method to perform dynamic programming on a given array of matrix dimensions. Thomas H. Cormen, CharlesE.
		 * Leiserson, Ronald L. Rivest, Clifford Stein Introduction to Algorithms, Third Edition, MIT Press, page 395.
		 */
		private void calculateOriginalTable() {
			for(int l = 2; l <= size; l++) {
				for(int i = 0; i < size - l + 1; i++) {
					int j = i + l - 1;
					// find opt cost of (i,j)
					int idx = i * size + j;
					costTable[idx] = Double.MAX_VALUE;
					for(int k = i; k <= j - 1; k++) {
						int idxL = i * size + k;
						int idxR = (k + 1) * size + j;
						// base multiplication cost
						double costM = dimsArray[i] * dimsArray[k + 1] * dimsArray[j + 1];
						double cost = costTable[idxL] + costTable[idxR] + costM;
						// find optimal split
						if(cost < costTable[idx]) {
							costTable[idx] = cost;
							splitTable[idx] = k;
						}
					}
					if(LOG.isTraceEnabled()) {
						LOG.trace("mmchainopt tId: " + tId + " [i=" + i + ",j=" + j + "]: cost = " + costTable[idx]
							+ ", split = " + splitTable[idx]);
					}
				}
			}
		}
	}

	protected static class Candidate {
		private int cId = -1; // bit position
		private final String cStr;
		private final int chainLength;
		private final IntArrayList indices;
		private final int repIdx;
		private int count;
		private int maxNonOverlapCount;
		private double cost;
		private final HashSet<Candidate> conflicts;
		private final HashSet<Integer> clusterIds;
		private BitSet conflictMask;

		public Candidate(String cStr, int chainLength, int repIdx) {
			this.cStr = cStr;
			this.chainLength = chainLength;
			this.repIdx = repIdx;
			this.count = 1;
			this.indices = new IntArrayList();
			this.indices.appendValue(repIdx);
			this.conflicts = new HashSet<>();
			this.clusterIds = new HashSet<>();
			this.conflictMask = new BitSet();
		}

		public int getId() {
			return cId;
		}

		public String getString() {
			return cStr;
		}

		public int getChainLength() {
			return chainLength;
		}

		public IntArrayList getIndices() {
			return indices;
		}

		public int getRepIdx() {
			return repIdx;
		}

		public int getCount() {
			return count;
		}

		public int getMaxNonOverlapCount() {
			return maxNonOverlapCount;
		}

		public double getCost() {
			return cost;
		}

		public HashSet<Candidate> getConflicts() {
			return conflicts;
		}

		public BitSet getConflictMask() {
			return conflictMask;
		}

		public void setId(int cId) {
			this.cId = cId;
		}

		public void setCost(double cost) {
			this.cost = cost;
		}

		public void setCount(int count) {
			this.count = count;
		}

		public void setMaxNonOverlapCount(int maxCount) {
			this.maxNonOverlapCount = maxCount;
		}

		public void setConflictMask(BitSet conflictMask) {
			this.conflictMask = conflictMask;
		}

		public void addIndex(int idx) {
			indices.appendValue(idx);
			count++;
		}

		public void sortIndices() {
			int size = indices.size();
			int[] vals = indices.extractValues();
			Arrays.sort(vals, 0, size);
		}

		public void addClusterIds(HashSet<Integer> ids) {
			clusterIds.addAll(ids);
		}

		public void addConflict(Candidate c) {
			conflicts.add(c);
		}

		public boolean isInMultipleClusters() {
			return clusterIds.size() > 1;
		}

		public double getMaxSaving() {
			return (maxNonOverlapCount - 1) * cost;
		}
	}

	private static void logTraceHop(Hop hop, int level) {
		String offset = Explain.getIdentation(level);
		LOG.trace(offset + "Hop " + hop.getName() + "(" + hop.getClass().getSimpleName() + ", " + hop.getHopID() + ")"
			+ " " + hop.getDim1() + "x" + hop.getDim2());
	}

	private static void logTraceReuse(Hop hop, int level) {
		if(hop.getInput().size() == 2) {
			String offset = Explain.getIdentation(level);
			LOG.trace(offset + "(");
			logTraceReuse(hop.getInput().get(0), level + 1);
			logTraceReuse(hop.getInput().get(1), level + 1);
			LOG.trace(offset + ")");
		}
		else {
			logTraceHop(hop, level);
		}
	}
}
