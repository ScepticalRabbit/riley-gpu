// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Image I/O (BMP Writer)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const lagomath = @import("../lagomath/lagomath.zig");
const imageops = @import("imageops.zig");
const texturetypes = @import("texturetypes.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const ImageFormat = enum {
    fimg,
    bmp,
    tiff,
};

pub const ImageSaveOpts = struct {
    format: ImageFormat = .bmp,
    file_bits: u8 = 8,
    scaling: imageops.ScaleStrategy = .none,
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn saveMonoImageBmp(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    file_path: []const u8,
    rows_num: usize,
    cols_num: usize,
    pixels: []const F,
    scaling: imageops.ScaleStrategy,
) !void {
    std.debug.assert(pixels.len == rows_num * cols_num);

    const scale_params = imageops.calcScalingParamsSlice(pixels, scaling);
    const factors = imageops.getScaleFactors(scaling, 8, scale_params);

    const row_bytes = cols_num * 3;
    const row_stride = (row_bytes + 3) & ~@as(usize, 3);
    const pixel_data_size = row_stride * rows_num;
    const file_size = 54 + pixel_data_size;

    const buffer = try outer_alloc.alloc(u8, file_size);
    defer outer_alloc.free(buffer);
    @memset(buffer, 0);

    // BMP File Header (14 bytes)
    buffer[0] = 'B';
    buffer[1] = 'M';
    std.mem.writeInt(u32, buffer[2..6], @intCast(file_size), .little);
    std.mem.writeInt(u32, buffer[10..14], 54, .little);

    // DIB Header (BITMAPINFOHEADER, 40 bytes)
    std.mem.writeInt(u32, buffer[14..18], 40, .little);
    std.mem.writeInt(i32, buffer[18..22], @intCast(cols_num), .little);
    std.mem.writeInt(i32, buffer[22..26], @intCast(rows_num), .little);
    std.mem.writeInt(u16, buffer[26..28], 1, .little);
    std.mem.writeInt(u16, buffer[28..30], 24, .little);
    std.mem.writeInt(u32, buffer[34..38], @intCast(pixel_data_size), .little);

    for (0..rows_num) |rr| {
        // BMP rows are stored bottom-to-top.
        const dst_row = rows_num - 1 - rr;
        const row_offset = 54 + dst_row * row_stride;
        for (0..cols_num) |cc| {
            const raw_val = pixels[rr * cols_num + cc];
            const mapped = if (scaling == .none)
                raw_val
            else
                raw_val * factors.mul + factors.add;
            const clamped = std.math.clamp(mapped, 0.0, 255.0);
            const byte_val: u8 = @intFromFloat(@round(clamped));
            const px_offset = row_offset + cc * 3;
            buffer[px_offset] = byte_val;
            buffer[px_offset + 1] = byte_val;
            buffer[px_offset + 2] = byte_val;
        }
    }

    const cwd = std.Io.Dir.cwd();
    if (std.fs.path.dirname(file_path)) |parent_dir| {
        try cwd.createDirPath(user_io, parent_dir);
    }
    try cwd.writeFile(user_io, .{
        .sub_path = file_path,
        .data = buffer,
    });
}

/// Load a Riley `.fimg` raw float image `[channel][row][column]`.
pub fn loadFIMG(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    file_path: []const u8,
) !lagomath.NDArray(F) {
    const cwd = std.Io.Dir.cwd();
    const raw_bytes = try cwd.readFileAlloc(
        user_io,
        file_path,
        outer_alloc,
        .unlimited,
    );
    defer outer_alloc.free(raw_bytes);

    if (raw_bytes.len < 4 or !std.mem.eql(u8, raw_bytes[0..4], "FIMG")) {
        return error.InvalidFormat;
    }

    var cursor: usize = 4;
    const width = try parseNextUsizeToken(raw_bytes, &cursor);
    const height = try parseNextUsizeToken(raw_bytes, &cursor);
    const chans = try parseNextUsizeToken(raw_bytes, &cursor);

    const sample_count = chans * height * width;
    if (sample_count == 0 or cursor >= raw_bytes.len) {
        return error.InvalidFormat;
    }

    const payload = raw_bytes[cursor..];
    if (payload.len % sample_count != 0) {
        return error.InvalidFormat;
    }
    const bytes_per_sample = payload.len / sample_count;
    if (bytes_per_sample != 4 and bytes_per_sample != 8) {
        return error.InvalidFormat;
    }

    const dims = [3]usize{ chans, height, width };
    var arr = try lagomath.NDArray(F).initFlat(outer_alloc, dims[0..]);
    errdefer {
        outer_alloc.free(arr.slice);
        arr.deinit(outer_alloc);
    }

    if (bytes_per_sample == 8) {
        for (0..sample_count) |ii| {
            const bits = std.mem.readInt(u64, payload[ii * 8 ..][0..8], .little);
            const val_f64: f64 = @bitCast(bits);
            arr.slice[ii] = @floatCast(val_f64);
        }
    } else {
        for (0..sample_count) |ii| {
            const bits = std.mem.readInt(u32, payload[ii * 4 ..][0..4], .little);
            const val_f32: f32 = @bitCast(bits);
            arr.slice[ii] = @floatCast(val_f32);
        }
    }

    return arr;
}

fn parseNextUsizeToken(bytes: []const u8, cursor: *usize) !usize {
    while (cursor.* < bytes.len) {
        const ch = bytes[cursor.*];
        if (ch == '#') {
            while (cursor.* < bytes.len and bytes[cursor.*] != '\n') {
                cursor.* += 1;
            }
            continue;
        }
        if (std.ascii.isWhitespace(ch)) {
            cursor.* += 1;
            continue;
        }
        break;
    }
    const start = cursor.*;
    while (cursor.* < bytes.len) {
        const ch = bytes[cursor.*];
        if (std.ascii.isWhitespace(ch) or ch == '#') {
            break;
        }
        cursor.* += 1;
    }
    if (cursor.* == start) {
        return error.InvalidFormat;
    }
    const parsed = try std.fmt.parseInt(usize, bytes[start..cursor.*], 10);
    // Consume the single delimiter byte that terminated the token (matching takeByte).
    if (cursor.* < bytes.len) {
        cursor.* += 1;
    }
    return parsed;
}

/// Load a BMP (8-bit paletted/grayscale or 24-bit BGR) into `TexDataFix(T, C)`.
pub fn loadBMP(
    comptime T: type,
    comptime CHANNELS: usize,
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    file_path: []const u8,
) !texturetypes.TexDataFix(T, CHANNELS) {
    const cwd = std.Io.Dir.cwd();
    const raw = try cwd.readFileAlloc(user_io, file_path, outer_alloc, .unlimited);
    defer outer_alloc.free(raw);

    if (raw.len < 54 or !std.mem.eql(u8, raw[0..2], "BM")) {
        return error.NotABMP;
    }

    const pixel_offset = std.mem.readInt(u32, raw[10..14], .little);
    const width_i = std.mem.readInt(i32, raw[18..22], .little);
    const height_i = std.mem.readInt(i32, raw[22..26], .little);
    const bit_count = std.mem.readInt(u16, raw[28..30], .little);

    const cols_num: usize = @intCast(@abs(width_i));
    const rows_num: usize = @intCast(@abs(height_i));
    const top_down = height_i < 0;

    var tex = try texturetypes.TexDataFix(T, CHANNELS).init(outer_alloc, rows_num, cols_num);
    errdefer tex.deinit(outer_alloc);

    const bytes_per_px: usize = @as(usize, bit_count) / 8;
    const row_bytes = cols_num * bytes_per_px;
    const row_stride = (row_bytes + 3) & ~@as(usize, 3);

    for (0..rows_num) |rr| {
        const src_row = if (top_down) rr else (rows_num - 1 - rr);
        const row_off = @as(usize, pixel_offset) + src_row * row_stride;
        for (0..cols_num) |cc| {
            const px_off = row_off + cc * bytes_per_px;
            if (CHANNELS == 1) {
                const byte_val = raw[px_off];
                tex.setVal(0, rr, cc, castTexSample(T, byte_val));
            } else if (CHANNELS == 3) {
                if (bytes_per_px >= 3) {
                    // BMP stores BGR
                    tex.setVal(0, rr, cc, castTexSample(T, raw[px_off + 2]));
                    tex.setVal(1, rr, cc, castTexSample(T, raw[px_off + 1]));
                    tex.setVal(2, rr, cc, castTexSample(T, raw[px_off + 0]));
                } else {
                    const byte_val = raw[px_off];
                    tex.setVal(0, rr, cc, castTexSample(T, byte_val));
                    tex.setVal(1, rr, cc, castTexSample(T, byte_val));
                    tex.setVal(2, rr, cc, castTexSample(T, byte_val));
                }
            }
        }
    }

    return tex;
}

/// Pure-Zig reader for uncompressed little-endian 8-bit/16-bit grayscale TIFFs.
pub fn loadTIFF(
    comptime T: type,
    comptime CHANNELS: usize,
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    file_path: []const u8,
) !texturetypes.TexDataFix(T, CHANNELS) {
    const cwd = std.Io.Dir.cwd();
    const raw = try cwd.readFileAlloc(user_io, file_path, outer_alloc, .unlimited);
    defer outer_alloc.free(raw);

    if (raw.len < 8) {
        return error.InvalidTiff;
    }
    const is_le = std.mem.eql(u8, raw[0..2], "II");
    if (!is_le) {
        return error.UnsupportedTiffEndian;
    }
    const magic = std.mem.readInt(u16, raw[2..4], .little);
    if (magic != 42) {
        return error.InvalidTiff;
    }
    const ifd_off = std.mem.readInt(u32, raw[4..8], .little);
    const num_entries = std.mem.readInt(u16, raw[ifd_off .. ifd_off + 2][0..2], .little);

    var cols_num: usize = 0;
    var rows_num: usize = 0;
    var bits_per_sample: usize = 8;
    var strip_offsets_val: usize = 0;
    var strip_offsets_count: usize = 0;
    var strip_offsets_type: u16 = 0;

    for (0..num_entries) |ee| {
        const off = @as(usize, ifd_off) + 2 + ee * 12;
        const tag = std.mem.readInt(u16, raw[off .. off + 2][0..2], .little);
        const field_type = std.mem.readInt(u16, raw[off + 2 .. off + 4][0..2], .little);
        const count = std.mem.readInt(u32, raw[off + 4 .. off + 8][0..4], .little);
        const val_u32 = std.mem.readInt(u32, raw[off + 8 .. off + 12][0..4], .little);
        const val_u16 = std.mem.readInt(u16, raw[off + 8 .. off + 10][0..2], .little);
        const val: usize = if (field_type == 3 and count == 1) val_u16 else val_u32;

        switch (tag) {
            256 => cols_num = val,
            257 => rows_num = val,
            258 => bits_per_sample = val,
            273 => {
                strip_offsets_val = val;
                strip_offsets_count = count;
                strip_offsets_type = field_type;
            },
            else => {},
        }
    }

    if (cols_num == 0 or rows_num == 0 or strip_offsets_count == 0) {
        return error.InvalidTiff;
    }

    const first_strip_off: usize = if (strip_offsets_count == 1)
        strip_offsets_val
    else if (strip_offsets_type == 4)
        std.mem.readInt(u32, raw[strip_offsets_val .. strip_offsets_val + 4][0..4], .little)
    else
        std.mem.readInt(u16, raw[strip_offsets_val .. strip_offsets_val + 2][0..2], .little);

    var tex = try texturetypes.TexDataFix(T, CHANNELS).init(outer_alloc, rows_num, cols_num);
    errdefer tex.deinit(outer_alloc);

    if (bits_per_sample == 16) {
        for (0..rows_num) |rr| {
            for (0..cols_num) |cc| {
                const pos = first_strip_off + (rr * cols_num + cc) * 2;
                const val16 = std.mem.readInt(u16, raw[pos .. pos + 2][0..2], .little);
                tex.setVal(0, rr, cc, castTexSample(T, val16));
            }
        }
    } else {
        for (0..rows_num) |rr| {
            for (0..cols_num) |cc| {
                const pos = first_strip_off + (rr * cols_num + cc);
                tex.setVal(0, rr, cc, castTexSample(T, raw[pos]));
            }
        }
    }

    return tex;
}

fn castTexSample(comptime T: type, val: anytype) T {
    return switch (@typeInfo(T)) {
        .int => @intCast(val),
        .float => @floatFromInt(val),
        else => @compileError("Unsupported texture sample type"),
    };
}
