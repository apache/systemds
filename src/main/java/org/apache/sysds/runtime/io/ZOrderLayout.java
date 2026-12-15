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


package org.apache.sysds.runtime.io;

import java.io.IOException;
import java.util.Arrays;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.SequenceFile;
import org.apache.hadoop.io.Text;
import org.apache.sysds.api.DMLScript;
import org.apache.sysds.conf.ConfigurationManager;
import org.apache.sysds.conf.DMLConfig;

/**
 * Tile order of a binary block file. The tiles are sorted by their square sector of {@code 2^sector} blocks, with
 * the sectors in row-major order, and by the Morton code of the tile within its sector. A file never splits a sector
 * of the aligned level, so every aligned sector of a level up to {@code level} is one contiguous run of records.
 */
public record ZOrderLayout(int sector, int level) {
	public static final long DEFAULT_WRITE_PARTITION_BYTES = 128L * 1024 * 1024;
	private static final Text ORDER = new Text("systemds.order");
	private static final Text SECTOR = new Text("systemds.order.sector");
	private static final Text LEVEL = new Text("systemds.order.level");

	/**
	 * Returns the configured target Z-order write partition size in bytes, or {@code <= 0} if disabled.
	 * When set to {@code "auto"}, enables Z-order writes with {@link #DEFAULT_WRITE_PARTITION_BYTES}
	 * only under OOC execution.
	 */
	public static long writePartitionBytes() {
		String val = ConfigurationManager.getDMLConfig().getTextValue(DMLConfig.OOC_WRITE_PARTITION_BYTES);
		if(val == null)
			return DMLScript.USE_OOC ? DEFAULT_WRITE_PARTITION_BYTES : 0;
		String trimmed = val.trim();
		if(trimmed.isEmpty() || trimmed.equalsIgnoreCase("auto"))
			return DMLScript.USE_OOC ? DEFAULT_WRITE_PARTITION_BYTES : 0;
		return Long.parseLong(trimmed);
	}

	/**
	 * Computes the width of a sector (2^k) given a matrix and its data characteristics and some target bytes.
	 */
	public static long computeSectorSpan(long rows, long cols, int blen, long nnz, long targetBytes) {
		if(rows <= 0 || cols <= 0 || blen <= 0 || targetBytes <= 0)
			throw new IllegalArgumentException("Invalid square partition dimensions or byte target");
		double density = nnz < 0 ? 1 : Math.min(1, nnz / ((double) rows * cols));
		long limit = (Math.max(rows, cols) - 1) / blen + 1;
		long blocks = 1;
		while(blocks < limit) {
			long nr = Math.min(rows, blocks * (long) blen);
			long nc = Math.min(cols, blocks * (long) blen);
			double tiles = Math.ceil((double) nr / blen) * Math.ceil((double) nc / blen);
			double bytes = Math.min(8, 12 * density) * nr * nc + 37 * tiles;
			if(bytes >= targetBytes || blocks > Long.MAX_VALUE / 2 / blen)
				break;
			blocks *= 2;
		}
		return blocks;
	}

	/**
	 * Returns the layout written for a matrix, or null if Z-order writes are disabled.
	 */
	public static ZOrderLayout of(long rows, long cols, int blen, long nnz) {
		long target = writePartitionBytes();
		if(rows <= 0 || cols <= 0 || blen <= 0 || target <= 0)
			return null;
		long blocks = computeSectorSpan(rows, cols, blen, nnz, target);
		int sector = Long.numberOfTrailingZeros(blocks);
		return new ZOrderLayout(sector, sector);
	}

	public static ZOrderLayout read(SequenceFile.Reader reader) {
		SequenceFile.Metadata metadata = reader.getMetadata();
		Text order = metadata.get(ORDER);
		if(order == null || !order.toString().equals("z"))
			return null;
		return new ZOrderLayout(Integer.parseInt(metadata.get(SECTOR).toString()),
			Integer.parseInt(metadata.get(LEVEL).toString()));
	}

	/**
	 * Returns the layout of all files of a binary block matrix, with the lowest aligned level of any file, or null if
	 * any file is not Z-ordered.
	 */
	public static ZOrderLayout read(Path path, Configuration job) throws IOException {
		FileSystem fs = IOUtilFunctions.getFileSystem(path, job);
		Path[] files = IOUtilFunctions.getSequenceFilePaths(fs, path);
		Arrays.sort(files);
		ZOrderLayout layout = null;
		for(Path file : files) {
			if(fs.getFileStatus(file).getLen() == 0)
				return null;
			try(SequenceFile.Reader reader = new SequenceFile.Reader(job, SequenceFile.Reader.file(file))) {
				ZOrderLayout current = read(reader);
				if(current == null || layout != null && layout.sector() != current.sector())
					return null;
				if(layout == null || current.level() < layout.level())
					layout = current;
			}
		}
		return layout;
	}

	public static long encode(long row, long col) {
		return spread(row) << 1 | spread(col);
	}

	public static long row(long code) {
		return compact(code >>> 1);
	}

	public static long col(long code) {
		return compact(code);
	}

	/**
	 * Returns the smallest Morton code at or after the given code whose tile lies within the first rows and columns
	 * of a square of {@code 2^level} tiles, or -1 if there is none.
	 */
	public static long ceil(long code, int level, long rows, long cols) {
		return ceil(code, level, 0, 0, 0, rows, cols);
	}

	public SequenceFile.Metadata metadata() {
		SequenceFile.Metadata metadata = new SequenceFile.Metadata();
		metadata.set(ORDER, new Text("z"));
		metadata.set(SECTOR, new Text(Integer.toString(sector)));
		metadata.set(LEVEL, new Text(Integer.toString(level)));
		return metadata;
	}

	public long span() {
		return 1L << sector;
	}

	/**
	 * Returns the Morton code of a tile, given by zero-based block indexes, within its sector.
	 */
	public long code(long row, long col) {
		return encode(row & span() - 1, col & span() - 1);
	}

	/**
	 * Returns whether a file may start at the tile with the given code.
	 */
	public boolean aligned(long code) {
		return (code & (1L << 2 * level) - 1) == 0;
	}

	/**
	 * Returns the layout of a file that holds a range of the row blocks: its aligned level is limited by where the
	 * range starts and, unless it ends with the matrix, where it ends.
	 */
	public ZOrderLayout rows(long firstRowBlock, long endRowBlock, long rowBlocks) {
		int aligned = level;
		if(firstRowBlock > 0)
			aligned = Math.min(aligned, Long.numberOfTrailingZeros(firstRowBlock));
		if(endRowBlock < rowBlocks)
			aligned = Math.min(aligned, Long.numberOfTrailingZeros(endRowBlock));
		return new ZOrderLayout(sector, aligned);
	}

	/**
	 * Visits the tiles of a range of row blocks in file order.
	 *
	 * @param firstRowBlock zero-based first row block
	 * @param endRowBlock   zero-based end row block, exclusive
	 * @param colBlocks     number of column blocks
	 * @param visitor       consumer of the zero-based block indexes
	 */
	public <E extends Exception> void forEach(long firstRowBlock, long endRowBlock, long colBlocks,
		TileVisitor<E> visitor) throws E {

		for(long row = firstRowBlock / span() * span(); row < endRowBlock; row += span())
			for(long col = 0; col < colBlocks; col += span()) {
				long rows = Math.min(span(), endRowBlock - row);
				long cols = Math.min(span(), colBlocks - col);
				for(long code = ceil(0, sector, rows, cols); code >= 0; code = ceil(code + 1, sector, rows, cols))
					if(row + row(code) >= firstRowBlock)
						visitor.visit(row + row(code), col + col(code));
			}
	}

	private static long ceil(long code, int level, long row, long col, long base, long rows, long cols) {
		if(row >= rows || col >= cols || base + (1L << 2 * level) <= code)
			return -1;
		if(level == 0)
			return base;
		long half = 1L << level - 1;
		long quarter = 1L << 2 * (level - 1);
		for(int quadrant = 0; quadrant < 4; quadrant++) {
			long result = ceil(code, level - 1, row + (quadrant >> 1) * half, col + (quadrant & 1) * half,
				base + quadrant * quarter, rows, cols);
			if(result >= 0)
				return result;
		}
		return -1;
	}

	/**
	 * Interleave bit coordinates into even bit positions (morton order encoding)
	 */
	private static long spread(long value) {
		long x = value & 0xFFFFFFFFL;
		x = (x | x << 16) & 0x0000FFFF0000FFFFL;
		x = (x | x << 8) & 0x00FF00FF00FF00FFL;
		x = (x | x << 4) & 0x0F0F0F0F0F0F0F0FL;
		x = (x | x << 2) & 0x3333333333333333L;
		return (x | x << 1) & 0x5555555555555555L;
	}

	/**
	 * Deinterleave bit coordinates from even bit positions (morton order encoding)
	 */
	private static long compact(long code) {
		long x = code & 0x5555555555555555L;
		x = (x | x >>> 1) & 0x3333333333333333L;
		x = (x | x >>> 2) & 0x0F0F0F0F0F0F0F0FL;
		x = (x | x >>> 4) & 0x00FF00FF00FF00FFL;
		x = (x | x >>> 8) & 0x0000FFFF0000FFFFL;
		return (x | x >>> 16) & 0x00000000FFFFFFFFL;
	}

	@FunctionalInterface
	public interface TileVisitor<E extends Exception> {
		void visit(long row, long col) throws E;
	}
}
