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

import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.channels.ClosedChannelException;
import java.nio.file.Path;
import java.util.Objects;

import org.apache.hadoop.fs.FSInputStream;

final class OOCDirectInputStream extends FSInputStream {
	private static final int ALIGNMENT = DirectRangeReader.ALIGNMENT;
	private final FileChannel _channel;
	private final int _readAheadBytes;
	private final DirectRangeReader.AlignedBuffer _aligned = new DirectRangeReader.AlignedBuffer();
	private long _bufferStart;
	private long _position;
	private long _bytesRead;

	OOCDirectInputStream(Path path, int bufferSize, boolean readAhead) throws IOException {
		if(bufferSize <= 0)
			throw new IllegalArgumentException("Direct read buffer size must be positive");
		_readAheadBytes = readAhead ? bufferSize : 0;
		_channel = DirectRangeReader.openDirectChannel(path);
		try {
			_aligned.ensureCapacity(bufferSize).limit(0);
		}
		catch(IOException | RuntimeException | Error e) {
			_channel.close();
			throw e;
		}
	}

	@Override
	public int read() throws IOException {
		byte[] value = new byte[1];
		return read(value, 0, 1) < 0 ? -1 : Byte.toUnsignedInt(value[0]);
	}

	@Override
	public int read(byte[] bytes, int offset, int length) throws IOException {
		if(!_channel.isOpen())
			throw new ClosedChannelException();
		Objects.checkFromIndexSize(offset, length, bytes.length);
		if(length == 0)
			return 0;
		ByteBuffer buffer = _aligned.buffer();
		if(_position < _bufferStart || _position >= _bufferStart + buffer.limit()) {
			long start = _position / ALIGNMENT * ALIGNMENT;
			int skip = (int) (_position - start);
			int size = (int) Math.min((long) length + skip, Integer.MAX_VALUE - 2L * ALIGNMENT);
			size = Math.max(DirectRangeReader.align(size), _readAheadBytes);
			buffer = _aligned.ensureCapacity(size);
			buffer.clear();
			buffer.limit(size);
			int total = 0;
			while(total <= skip && buffer.hasRemaining()) {
				int n = _channel.read(buffer, start + total);
				if(n < 0)
					break;
				total += n;
				_bytesRead += n;
			}
			buffer.flip();
			_bufferStart = start;
			if(total <= skip)
				return -1;
		}
		buffer.position((int) (_position - _bufferStart));
		int n = Math.min(length, buffer.remaining());
		buffer.get(bytes, offset, n);
		_position += n;
		return n;
	}

	@Override
	public void seek(long position) throws IOException {
		if(position < 0)
			throw new EOFException("Negative seek offset");
		_position = position;
	}

	@Override
	public long getPos() {
		return _position;
	}

	@Override
	public boolean seekToNewSource(long position) {
		return false;
	}

	long getBytesRead() {
		return _bytesRead;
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
}
