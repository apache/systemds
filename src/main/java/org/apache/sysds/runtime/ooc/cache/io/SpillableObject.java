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

import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

public interface SpillableObject {
	void write(DataOutput out) throws IOException;
	void read(DataInput in) throws IOException;
	long size();

	/** Freezes this object against further in-place mutations before spilling; returns false if a mutation is active. */
	default boolean trySeal() {
		return true;
	}

	/** Returns true while a writer holds the in-place mutation claim on this resident object. */
	default boolean isMutating() {
		return false;
	}

	default Object getMeta() {
		return null;
	}
}
