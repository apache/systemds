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
import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

import com.sun.nio.file.ExtendedOpenOption;
import org.apache.hadoop.util.CleanerUtil;

/** Range reader supporting aligned {@code O_DIRECT} reads with an off-heap buffer and a chunked heap fallback. */
final class DirectRangeReader implements Closeable, ReaderPool.TrimmableReader {
	static final int ALIGNMENT = 4096;
	private static final int MAX_CACHED_HEAP_BYTES = 512 * 1024;
	private static final int HEAP_READ_CHUNK_BYTES = 64 * 1024;

	private final Path _path;
	private final boolean _direct;
	private final FileChannel _channel;
	private final AlignedBuffer _aligned = new AlignedBuffer();
	private byte[] _heapBuffer;

	DirectRangeReader(Path path) throws IOException {
		this(path, true);
	}

	DirectRangeReader(Path path, boolean direct) throws IOException {
		_path = path;
		_direct = direct;
		_channel = direct ? openDirectChannel(path) : FileChannel.open(path, StandardOpenOption.READ);
	}

	static FileChannel openDirectChannel(Path path) throws IOException {
		if(!CleanerUtil.UNMAP_SUPPORTED)
			throw new IOException("OOC direct buffer cleanup unavailable: " + CleanerUtil.UNMAP_NOT_SUPPORTED_REASON);
		try {
			return FileChannel.open(path, StandardOpenOption.READ, ExtendedOpenOption.DIRECT);
		}
		catch(UnsupportedOperationException e) {
			throw new IOException("OOC direct reads are not supported for " + path, e);
		}
	}

	static void freeBuffer(ByteBuffer allocation) throws IOException {
		if(allocation != null)
			CleanerUtil.getCleaner().freeBuffer(allocation);
	}

	static int align(int size) {
		return (size + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
	}

	ByteBuffer read(long offset, int length) throws IOException {
		if(!_direct)
			return readHeap(offset, length);
		long alignedStart = offset / ALIGNMENT * ALIGNMENT;
		int skip = (int) (offset - alignedStart);
		int readLength = align(skip + length);
		ByteBuffer buffer = _aligned.ensureCapacity(readLength);
		buffer.clear();
		buffer.limit(readLength);
		int bytesRead = 0;
		while(bytesRead < skip + length) {
			int n = _channel.read(buffer, alignedStart + bytesRead);
			if(n < 0)
				throw new EOFException("Short direct read at " + offset + " in " + _path);
			bytesRead += n;
		}
		buffer.limit(skip + length);
		buffer.position(skip);
		buffer.order(ByteOrder.BIG_ENDIAN);
		return buffer;
	}

	ByteBuffer readHeap(long offset, int length) throws IOException {
		byte[] target;
		if(length <= MAX_CACHED_HEAP_BYTES) {
			if(_heapBuffer == null || _heapBuffer.length < length)
				_heapBuffer = new byte[length];
			target = _heapBuffer;
		}
		else
			target = new byte[length];
		if(!_direct) {
			ByteBuffer buf = ByteBuffer.wrap(target, 0, length).order(ByteOrder.BIG_ENDIAN);
			long pos = offset;
			while(buf.position() < length) {
				buf.limit(Math.min(length, buf.position() + HEAP_READ_CHUNK_BYTES));
				int n = _channel.read(buf, pos);
				if(n < 0)
					throw new EOFException("Short read at " + offset + " in " + _path);
				pos += n;
			}
			buf.flip();
			return buf;
		}
		ByteBuffer direct = read(offset, length);
		direct.get(target, 0, length);
		return ByteBuffer.wrap(target, 0, length).order(ByteOrder.BIG_ENDIAN);
	}

	@Override
	public long retainedDirectBytes() {
		return _aligned.capacityBytes();
	}

	@Override
	public void releaseDirectBuffer() {
		try {
			_aligned.close();
		}
		catch(IOException ignored) {
		}
	}

	@Override
	public void close() throws IOException {
		try {
			_channel.close();
		}
		finally {
			_aligned.close();
		}
	}

	static final class AlignedBuffer implements Closeable {
		private ByteBuffer _allocation;
		private ByteBuffer _buffer;

		ByteBuffer buffer() {
			return _buffer;
		}

		long capacityBytes() {
			return _allocation == null ? 0L : _allocation.capacity();
		}

		ByteBuffer ensureCapacity(int size) throws IOException {
			int aligned = align(size);
			if(_buffer != null && _buffer.capacity() >= aligned)
				return _buffer;
			close();
			_allocation = ByteBuffer.allocateDirect(aligned + ALIGNMENT);
			_buffer = _allocation.alignedSlice(ALIGNMENT);
			return _buffer;
		}

		@Override
		public void close() throws IOException {
			if(_allocation != null) {
				freeBuffer(_allocation);
				_allocation = null;
				_buffer = null;
			}
		}
	}
}
