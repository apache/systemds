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

package org.apache.sysds.runtime.ooc.cache;

import org.apache.sysds.api.DMLScript;
import org.apache.sysds.runtime.controlprogram.parfor.util.IDSequence;
import org.apache.sysds.runtime.instructions.ooc.TeeOOCInstruction;
import org.apache.sysds.runtime.ooc.cache.io.OOCIOHandler;
import org.apache.sysds.runtime.ooc.cache.io.OOCMatrixIOHandler;
import org.apache.sysds.runtime.ooc.stats.OOCEventLog;
import org.apache.sysds.utils.Statistics;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicReference;

public class OOCCacheManager {
	private static final double OOC_BUFFER_PERCENTAGE = 0.2;
	private static final double OOC_BUFFER_PERCENTAGE_HARD = 0.3;
	private static final long _evictionLimit;
	private static final long _hardLimit;
	private static final IDSequence _streamSeq = new IDSequence();

	private static final AtomicReference<OOCIOHandler> _ioHandler;
	private static final AtomicReference<OOCCache> _globalCache;

	static {
		_evictionLimit = (long) (Runtime.getRuntime().maxMemory() * OOC_BUFFER_PERCENTAGE);
		_hardLimit = (long) (Runtime.getRuntime().maxMemory() * OOC_BUFFER_PERCENTAGE_HARD);
		_ioHandler = new AtomicReference<>();
		_globalCache = new AtomicReference<>();
	}

	public static long nextStreamId() {
		return _streamSeq.getNextID();
	}

	public static void reset() {
		TeeOOCInstruction.reset();
		OOCIOHandler ioHandler = _ioHandler.getAndSet(null);
		OOCCache globalCache = _globalCache.getAndSet(null);
		if(globalCache != null)
			globalCache.shutdown();
		else if(ioHandler != null)
			ioHandler.shutdown();

		if(DMLScript.OOC_STATISTICS)
			Statistics.resetOOCEvictionStats();

		if(DMLScript.OOC_LOG_EVENTS) {
			try {
				String csv = OOCEventLog.getComputeEventsCSV();
				Files.writeString(Path.of(DMLScript.OOC_LOG_PATH, "ComputeEventLog.csv"), csv);
				csv = OOCEventLog.getDiskReadEventsCSV();
				Files.writeString(Path.of(DMLScript.OOC_LOG_PATH, "DiskReadEventLog.csv"), csv);
				csv = OOCEventLog.getDiskWriteEventsCSV();
				Files.writeString(Path.of(DMLScript.OOC_LOG_PATH, "DiskWriteEventLog.csv"), csv);
				System.out.println("Event logs written to: " + DMLScript.OOC_LOG_PATH);
			}
			catch(IOException e) {
				System.err.println("Could not write event logs: " + e.getMessage());
			}
			OOCEventLog.clear();
		}
	}

	public static OOCCache getGlobalCache() {
		while(true) {
			OOCCache cache = _globalCache.get();
			if(cache != null)
				return cache;
			OOCIOHandler ioHandler = new OOCMatrixIOHandler();
			cache = new OOCCacheImpl(ioHandler, _hardLimit, _evictionLimit);
			if(_globalCache.compareAndSet(null, cache)) {
				_ioHandler.set(ioHandler);
				return cache;
			}
			cache.shutdown();
		}
	}

	public static OOCIOHandler getIOHandler() {
		OOCIOHandler io = _ioHandler.get();
		if(io != null)
			return io;
		getGlobalCache();
		return _ioHandler.get();
	}
}
