// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Image I/O (BMP Writer)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const imageops = @import("imageops.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const ImageFormat = enum {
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
