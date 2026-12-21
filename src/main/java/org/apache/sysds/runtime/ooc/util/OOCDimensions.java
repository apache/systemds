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

package org.apache.sysds.runtime.ooc.util;

import java.util.ArrayList;
import java.util.List;

import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.controlprogram.caching.MatrixObject;
import org.apache.sysds.runtime.meta.DataCharacteristics;

public final class OOCDimensions {
	private OOCDimensions() {
	}

	public static boolean known(MatrixObject... inputs) {
		for(MatrixObject input : inputs)
			if(!known(input))
				return false;
		return true;
	}

	public static boolean known(DataCharacteristics dc) {
		return dc != null && dc.dimsKnown() && dc.getBlocksize() > 0;
	}

	public static boolean known(MatrixObject input) {
		return input != null && known(input.getDataCharacteristics());
	}

	/** Fails if any non-null input has unresolved dimensions or block size. */
	public static void require(String opcode, MatrixObject... inputs) {
		List<String> unresolved = new ArrayList<>();
		for(int i = 0; i < inputs.length; i++)
			if(inputs[i] != null && !known(inputs[i]))
				unresolved.add("input " + (i + 1) + " " + describe(inputs[i]));
		if(!unresolved.isEmpty())
			throw new DMLRuntimeException("OOC " + opcode + " requires known input dimensions: "
				+ String.join(", ", unresolved));
	}

	private static String describe(MatrixObject input) {
		DataCharacteristics dc = input.getDataCharacteristics();
		if(dc == null)
			return "without characteristics";
		return dc.getRows() + "x" + dc.getCols() + " (blocksize " + dc.getBlocksize() + ")";
	}
}
