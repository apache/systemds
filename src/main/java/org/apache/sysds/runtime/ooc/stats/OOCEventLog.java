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

package org.apache.sysds.runtime.ooc.stats;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;

import org.apache.commons.logging.Log;
import org.apache.commons.logging.LogFactory;
import org.apache.sysds.api.DMLScript;

public class OOCEventLog {
	private static final Log LOG = LogFactory.getLog(OOCEventLog.class.getName());
	private static final AtomicInteger _callerCtr = new AtomicInteger(0);
	private static final ConcurrentHashMap<Integer, String> _callerNames = new ConcurrentHashMap<>();

	private static final AtomicInteger _logCtr = new AtomicInteger(0);
	private static EventType[] _eventTypes;
	private static long[] _startTimestamps;
	private static long[] _endTimestamps;
	private static int[] _callerIds;
	private static long[] _threadIds;
	private static long[] _data;

	public static void setup(int maxNumEvents) {
		_eventTypes = DMLScript.OOC_LOG_EVENTS ? new EventType[maxNumEvents] : null;
		_startTimestamps = DMLScript.OOC_LOG_EVENTS ? new long[maxNumEvents] : null;
		_endTimestamps = DMLScript.OOC_LOG_EVENTS ? new long[maxNumEvents] : null;
		_callerIds = DMLScript.OOC_LOG_EVENTS ? new int[maxNumEvents] : null;
		_threadIds = DMLScript.OOC_LOG_EVENTS ? new long[maxNumEvents] : null;
		_data = DMLScript.OOC_LOG_EVENTS ? new long[maxNumEvents] : null;
	}

	public static int registerCaller(String callerName) {
		if(!DMLScript.OOC_LOG_EVENTS)
			return 0;
		int callerId = _callerCtr.incrementAndGet();
		_callerNames.put(callerId, callerName);
		return callerId;
	}

	public static void onComputeEvent(int callerId, long startTimestamp, long endTimestamp) {
		if(_eventTypes == null)
			return;
		int idx = _logCtr.getAndIncrement();
		if(idx >= _eventTypes.length)
			return;
		_eventTypes[idx] = EventType.COMPUTE;
		_startTimestamps[idx] = startTimestamp;
		_endTimestamps[idx] = endTimestamp;
		_callerIds[idx] = callerId;
		_threadIds[idx] = Thread.currentThread().getId();
	}

	public static void onDiskWriteEvent(int callerId, long startTimestamp, long endTimestamp, long size) {
		if(_eventTypes == null)
			return;
		int idx = _logCtr.getAndIncrement();
		if(idx >= _eventTypes.length)
			return;
		_eventTypes[idx] = EventType.DISK_WRITE;
		_startTimestamps[idx] = startTimestamp;
		_endTimestamps[idx] = endTimestamp;
		_callerIds[idx] = callerId;
		_threadIds[idx] = Thread.currentThread().getId();
		_data[idx] = size;
	}

	public static void onDiskReadEvent(int callerId, long startTimestamp, long endTimestamp, long size) {
		if(_eventTypes == null)
			return;
		int idx = _logCtr.getAndIncrement();
		if(idx >= _eventTypes.length)
			return;
		_eventTypes[idx] = EventType.DISK_READ;
		_startTimestamps[idx] = startTimestamp;
		_endTimestamps[idx] = endTimestamp;
		_callerIds[idx] = callerId;
		_threadIds[idx] = Thread.currentThread().getId();
		_data[idx] = size;
	}

	public static String getComputeEventsCSV() {
		return getFilteredCSV("ThreadID,CallerID,StartNanos,EndNanos\n", EventType.COMPUTE, false);
	}

	public static String getDiskReadEventsCSV() {
		return getFilteredCSV("ThreadID,CallerID,StartNanos,EndNanos,NumBytes\n", EventType.DISK_READ, true);
	}

	public static String getDiskWriteEventsCSV() {
		return getFilteredCSV("ThreadID,CallerID,StartNanos,EndNanos,NumBytes\n", EventType.DISK_WRITE, true);
	}

	private static String getFilteredCSV(String header, EventType filter, boolean data) {
		StringBuilder sb = new StringBuilder();
		sb.append(header);
		if(_eventTypes == null)
			return sb.toString();

		int maxIdx = Math.min(_logCtr.get(), _eventTypes.length);
		for(int i = 0; i < maxIdx; i++) {
			if(_eventTypes[i] != filter)
				continue;
			sb.append(_threadIds[i]);
			sb.append(',');
			sb.append(_callerNames.get(_callerIds[i]));
			sb.append(',');
			sb.append(_startTimestamps[i]);
			sb.append(',');
			sb.append(_endTimestamps[i]);
			if(data) {
				sb.append(',');
				sb.append(_data[i]);
			}
			sb.append('\n');
		}

		return sb.toString();
	}

	public static void writeAndClear() {
		if(!DMLScript.OOC_LOG_EVENTS)
			return;
		try {
			Files.writeString(Path.of(DMLScript.OOC_LOG_PATH, "ComputeEventLog.csv"), getComputeEventsCSV());
			Files.writeString(Path.of(DMLScript.OOC_LOG_PATH, "DiskReadEventLog.csv"), getDiskReadEventsCSV());
			Files.writeString(Path.of(DMLScript.OOC_LOG_PATH, "DiskWriteEventLog.csv"), getDiskWriteEventsCSV());
			LOG.info("Event logs written to: " + DMLScript.OOC_LOG_PATH);
		}
		catch(IOException e) {
			LOG.error("Could not write event logs: " + e.getMessage(), e);
		}
		clear();
	}

	public static void clear() {
		_callerCtr.set(0);
		_logCtr.set(0);
		_callerNames.clear();
	}

	public enum EventType {
		COMPUTE,
		DISK_WRITE,
		DISK_READ
	}
}
