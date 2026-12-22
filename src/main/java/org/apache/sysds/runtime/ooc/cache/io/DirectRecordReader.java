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

import java.io.Closeable;
import java.io.DataInput;
import java.io.EOFException;
import java.io.IOException;
import java.net.URI;
import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.nio.file.Paths;

import org.apache.sysds.runtime.instructions.spark.data.IndexedMatrixValue;
import org.apache.sysds.runtime.matrix.data.MatrixBlock;
import org.apache.sysds.runtime.matrix.data.MatrixIndexes;
import org.apache.sysds.runtime.ooc.data.PackedIndexedMatrixValue;
import org.apache.sysds.runtime.ooc.util.OOCUtils;
import org.apache.sysds.runtime.util.ByteBufferDataInput;

/** Reads uncompressed Hadoop SequenceFile {@link MatrixBlock} records and contiguous record groups via {@link DirectRangeReader}. */
final class DirectRecordReader implements Closeable, ReaderPool.TrimmableReader {
	static final int SYNC_ESCAPE = -1;
	static final int SYNC_BYTES = 16;
	static final int MIN_KEY_BYTES = 16;

	private final DirectRangeReader _reader;

	DirectRecordReader(String file) throws IOException {
		URI uri = new org.apache.hadoop.fs.Path(file).toUri();
		Path path = uri.getScheme() == null ? Paths.get(file) : Paths.get(uri);
		_reader = new DirectRangeReader(path);
	}

	IndexedMatrixValue read(String path, long offset, int sourceRecordLength, MatrixBlock matrix) throws IOException {
		ByteBuffer buffer = _reader.read(offset, sourceRecordLength);
		return readRecord(path, offset, buffer, matrix);
	}

	PackedIndexedMatrixValue readGroup(String path, long offset, int sourceRecordLength, int count) throws IOException {
		ByteBuffer buffer = _reader.read(offset, sourceRecordLength);
		int start = buffer.position();
		IndexedMatrixValue[] values = new IndexedMatrixValue[count];
		long[] sizes = new long[count];
		for(int i = 0; i < count; i++) {
			IndexedMatrixValue value = readRecord(path, offset + buffer.position() - start, buffer, new MatrixBlock());
			values[i] = value;
			sizes[i] = OOCUtils.memoryCharge(value);
		}
		if(buffer.hasRemaining())
			throw new IOException("Unexpected trailing bytes in source group at " + offset + " in " + path);
		return PackedIndexedMatrixValue.fromOwnedArrays(values, sizes);
	}

	static long readValueLength(DataInput in, long offset, Object path) throws IOException {
		int recordLength;
		try {
			recordLength = in.readInt();
			if(recordLength == SYNC_ESCAPE) {
				in.skipBytes(SYNC_BYTES);
				recordLength = in.readInt();
			}
		}
		catch(EOFException e) {
			return -1;
		}
		int keyLength = in.readInt();
		if(keyLength < MIN_KEY_BYTES || recordLength < keyLength)
			throw new IOException("Invalid SequenceFile record at " + offset + " in " + path);
		return recordLength - keyLength;
	}

	private static IndexedMatrixValue readRecord(String path, long offset, ByteBuffer buffer, MatrixBlock matrix)
		throws IOException {
		int recordLength = buffer.getInt();
		if(recordLength == SYNC_ESCAPE) {
			buffer.position(buffer.position() + SYNC_BYTES);
			recordLength = buffer.getInt();
		}
		int keyLength = buffer.getInt();
		if(keyLength < MIN_KEY_BYTES || recordLength < keyLength || recordLength > buffer.remaining())
			throw new IOException("Invalid SequenceFile record at " + offset + " in " + path);

		ByteBufferDataInput input = new ByteBufferDataInput(buffer);
		MatrixIndexes indexes = new MatrixIndexes();
		indexes.readFields(input);
		if(keyLength > MIN_KEY_BYTES)
			input.skipBytes(keyLength - MIN_KEY_BYTES);
		int valueEnd = buffer.position() + recordLength - keyLength;
		matrix.readFields(input);
		if(buffer.position() != valueEnd)
			throw new IOException("Matrix block consumed " + (buffer.position() - valueEnd)
				+ " unexpected bytes at " + offset + " in " + path);
		return new IndexedMatrixValue(indexes, matrix);
	}

	@Override
	public long retainedDirectBytes() {
		return _reader.retainedDirectBytes();
	}

	@Override
	public void releaseDirectBuffer() {
		_reader.releaseDirectBuffer();
	}

	@Override
	public void close() throws IOException {
		_reader.close();
	}
}
