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

package org.apache.sysds.runtime.ooc.planning;

import java.util.ArrayList;
import java.util.List;

public record OOCRelationalProperties(List<Projection> projections, List<Match> matches) {
	public enum Axis {
		ROW, COL
	}

	public record Projection(int input, Axis source, Axis output) {
	}

	public record Match(int left, Axis leftAxis, int right, Axis rightAxis) {
	}

	public static final OOCRelationalProperties UNKNOWN = new OOCRelationalProperties(List.of(), List.of());
	public static final OOCRelationalProperties IDENTITY = new OOCRelationalProperties(List.of(
		new Projection(0, Axis.ROW, Axis.ROW), new Projection(0, Axis.COL, Axis.COL)), List.of());
	public static final OOCRelationalProperties TRANSPOSE = new OOCRelationalProperties(List.of(
		new Projection(0, Axis.COL, Axis.ROW), new Projection(0, Axis.ROW, Axis.COL)), List.of());
	public static final OOCRelationalProperties ROW_REDUCE = new OOCRelationalProperties(
		List.of(new Projection(0, Axis.ROW, Axis.ROW)), List.of());
	public static final OOCRelationalProperties COL_REDUCE = new OOCRelationalProperties(
		List.of(new Projection(0, Axis.COL, Axis.COL)), List.of());
	public static final OOCRelationalProperties ROW_BROADCAST = new OOCRelationalProperties(IDENTITY.projections(),
		List.of(new Match(0, Axis.ROW, 1, Axis.ROW)));
	public static final OOCRelationalProperties COL_BROADCAST = new OOCRelationalProperties(IDENTITY.projections(),
		List.of(new Match(0, Axis.COL, 1, Axis.COL)));
	public static final OOCRelationalProperties KEY_JOIN = new OOCRelationalProperties(List.of(
		new Projection(0, Axis.ROW, Axis.ROW), new Projection(0, Axis.COL, Axis.COL),
		new Projection(1, Axis.ROW, Axis.ROW), new Projection(1, Axis.COL, Axis.COL)),
		List.of(new Match(0, Axis.ROW, 1, Axis.ROW), new Match(0, Axis.COL, 1, Axis.COL)));

	public OOCRelationalProperties {
		projections = List.copyOf(projections);
		matches = List.copyOf(matches);
	}

	public static OOCRelationalProperties keyJoin(int inputCount, boolean projectOutput) {
		if(inputCount == 2 && projectOutput)
			return KEY_JOIN;
		List<Projection> projections = new ArrayList<>(projectOutput ? inputCount * 2 : 0);
		List<Match> matches = new ArrayList<>((inputCount - 1) * 2);
		for(int i = 0; i < inputCount; i++) {
			if(projectOutput) {
				projections.add(new Projection(i, Axis.ROW, Axis.ROW));
				projections.add(new Projection(i, Axis.COL, Axis.COL));
			}
			if(i > 0) {
				matches.add(new Match(0, Axis.ROW, i, Axis.ROW));
				matches.add(new Match(0, Axis.COL, i, Axis.COL));
			}
		}
		return new OOCRelationalProperties(projections, matches);
	}
}
