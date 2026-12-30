// --------------------------------------------------------------------------------------
// Riley GPU: Demo Parity Test Suite (`zig build test-demos`)
//
// Compares all 16 migrated Riley demos' rendered outputs (`out/demo*`) against
// CPU Riley's demo outputs (`<cpu-riley-dir>/out/demo*`, default `../riley-raster`).
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const build_options = @import("build_options");
const rgpu = @import("rileygpu");
const luca = rgpu.luca;
const lm = rgpu.lm;
const goldcmp = @import("dev_support/goldcmp.zig");
const testsuites = @import("dev_support/testsuites.zig");
const F = rgpu.maths.F;

const cpu_riley_dir: []const u8 = build_options.cpu_riley_dir;

const demo_dirs = [_][]const u8{
    "demo00_quickstart",
    "demo00b_procedural_quickstart",
    "demo01_sphere",
    "demo01b_procedural_sphere",
    "demo02a_rabbits_mono",
    "demo02b_rabbits_rgb",
    "demo02c_rabbits_fields",
    "demo02d_rabbit_procedural",
    "demo03_dicuq",
    "demo04_stereocal",
    "demo05_cameramodels",
    "demo06_featurezoo",
    "demo07_shaderpipe_quickstart",
    "demo08_shaderpipe_gallery",
    "demo09_diciruq",
    "demo10_sphere_lit",
};

const FileStats = struct {
    total_files: usize = 0,
    exact_files: usize = 0,
    max_pixel_diff: u32 = 0,
    max_mismatch_frac: f64 = 0.0,
};

test "demos parity: all 16 migrated GPU demos match CPU Riley outputs" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const start = std.Io.Clock.Timestamp.now(io, .awake);
    try testsuites.printStatus(
        io,
        "\nComparing 16 GPU demos (out/) against CPU Riley ({s}/out/):\n",
        .{cpu_riley_dir},
    );

    var grand_files: usize = 0;
    var grand_exact: usize = 0;
    var any_failed = false;
    for (demo_dirs) |demo_name| {
        const cpu_dir_path = try std.fmt.allocPrint(
            aa,
            "{s}/out/{s}",
            .{ cpu_riley_dir, demo_name },
        );
        const gpu_dir_path = try std.fmt.allocPrint(aa, "out/{s}", .{demo_name});

        const demo_start = std.Io.Clock.Timestamp.now(io, .awake);
        var stats = FileStats{};
        compareDirRecursive(aa, io, cpu_dir_path, gpu_dir_path, &stats) catch {
            any_failed = true;
            const dt = testsuites.durationToSeconds(
                demo_start,
                std.Io.Clock.Timestamp.now(io, .awake),
            );
            try testsuites.printStatus(
                io,
                "  [FAIL] {s:<32} files={d:>3}  exact={d:>3}  max_diff={d:>4}  diff_pct={d:.4}%  ({d:.2}s)\n",
                .{
                    demo_name,
                    stats.total_files,
                    stats.exact_files,
                    stats.max_pixel_diff,
                    stats.max_mismatch_frac * 100.0,
                    dt,
                },
            );
            continue;
        };
        try std.testing.expect(stats.total_files > 0);

        grand_files += stats.total_files;
        grand_exact += stats.exact_files;
        const dt = testsuites.durationToSeconds(
            demo_start,
            std.Io.Clock.Timestamp.now(io, .awake),
        );
        try testsuites.printStatus(
            io,
            "  [PASS] {s:<32} files={d:>3}  exact={d:>3}  max_diff={d:>4}  diff_pct={d:.4}%  ({d:.2}s)\n",
            .{
                demo_name,
                stats.total_files,
                stats.exact_files,
                stats.max_pixel_diff,
                stats.max_mismatch_frac * 100.0,
                dt,
            },
        );
    }

    if (any_failed) return error.DemoParityFailed;

    const total_s = testsuites.durationToSeconds(start, std.Io.Clock.Timestamp.now(io, .awake));
    try testsuites.printStatus(
        io,
        "\nAll 16 demos verified: {d}/{d} files byte-exact. Took {d:.3} seconds.\n\n",
        .{ grand_exact, grand_files, total_s },
    );
}

fn compareDirRecursive(
    alloc: std.mem.Allocator,
    io: std.Io,
    cpu_dir_path: []const u8,
    gpu_dir_path: []const u8,
    stats: *FileStats,
) !void {
    var cpu_dir = std.Io.Dir.cwd().openDir(io, cpu_dir_path, .{ .iterate = true }) catch |err| {
        std.debug.print(
            "\nMissing CPU Riley demo output directory: {s} ({s})\n" ++
                "Run `cd {s} && zig build run-all-demos -Doptimize=ReleaseFast` first.\n",
            .{ cpu_dir_path, @errorName(err), cpu_riley_dir },
        );
        return err;
    };
    defer cpu_dir.close(io);

    var iter = cpu_dir.iterate();
    while (try iter.next(io)) |entry| {
        const cpu_child = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ cpu_dir_path, entry.name });
        const gpu_child = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ gpu_dir_path, entry.name });

        if (entry.kind == .directory) {
            try compareDirRecursive(alloc, io, cpu_child, gpu_child, stats);
        } else if (entry.kind == .file) {
            stats.total_files += 1;
            try compareDemoFile(alloc, io, cpu_child, gpu_child, stats);
        }
    }
}

fn compareDemoFile(
    alloc: std.mem.Allocator,
    io: std.Io,
    cpu_path: []const u8,
    gpu_path: []const u8,
    stats: *FileStats,
) !void {
    const cpu_bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        cpu_path,
        alloc,
        .limited(64 * 1024 * 1024),
    );
    defer alloc.free(cpu_bytes);

    const gpu_bytes = std.Io.Dir.cwd().readFileAlloc(
        io,
        gpu_path,
        alloc,
        .limited(64 * 1024 * 1024),
    ) catch |err| {
        std.debug.print("\nMissing GPU demo output file: {s} ({s})\n", .{ gpu_path, @errorName(err) });
        return err;
    };
    defer alloc.free(gpu_bytes);

    if (std.mem.eql(u8, cpu_bytes, gpu_bytes)) {
        stats.exact_files += 1;
        return;
    }

    if (std.mem.endsWith(u8, cpu_path, ".bmp")) {
        try compareBmpBytes(alloc, io, cpu_path, cpu_bytes, gpu_bytes, stats);
    } else if (std.mem.endsWith(u8, cpu_path, ".ppm")) {
        try comparePpmBytes(cpu_path, cpu_bytes, gpu_bytes, stats);
    } else if (std.mem.endsWith(u8, cpu_path, ".tiff") or std.mem.endsWith(u8, cpu_path, ".tif")) {
        try compareTiffFiles(alloc, io, cpu_path, gpu_path, stats);
    } else {
        std.debug.print("\nNON-IMAGE FILE MISMATCH: {s} vs {s}\n", .{ cpu_path, gpu_path });
        return error.DemoFileMismatch;
    }
}

fn compareBmpBytes(
    alloc: std.mem.Allocator,
    io: std.Io,
    label: []const u8,
    cpu_bytes: []const u8,
    gpu_bytes: []const u8,
    stats: *FileStats,
) !void {
    if (cpu_bytes.len != gpu_bytes.len or cpu_bytes.len < 54) {
        std.debug.print(
            "\nBMP SIZE MISMATCH ({s}): cpu={d} gpu={d}\n",
            .{ label, cpu_bytes.len, gpu_bytes.len },
        );
        return error.BmpSizeMismatch;
    }
    const data_off: usize = std.mem.readInt(u32, cpu_bytes[10..14], .little);
    if (!std.mem.eql(u8, cpu_bytes[0..data_off], gpu_bytes[0..data_off])) {
        std.debug.print("\nBMP HEADER MISMATCH ({s})\n", .{label});
        return error.BmpHeaderMismatch;
    }

    const total_samples = cpu_bytes.len - data_off;
    var diff_gt1: usize = 0;
    var max_diff: u32 = 0;
    for (cpu_bytes[data_off..], gpu_bytes[data_off..]) |cb, gb| {
        const diff: u32 = if (cb > gb) cb - gb else gb - cb;
        if (diff > max_diff) max_diff = diff;
        if (diff > 1) diff_gt1 += 1;
    }

    const frac = @as(f64, @floatFromInt(diff_gt1)) / @as(f64, @floatFromInt(@max(total_samples, 1)));
    if (max_diff > stats.max_pixel_diff) stats.max_pixel_diff = max_diff;
    if (frac > stats.max_mismatch_frac) stats.max_mismatch_frac = frac;

    if (frac > 0.001) {
        dumpBmpFailArtifacts(alloc, io, label, cpu_bytes, gpu_bytes) catch {};
        std.debug.print(
            "\nBMP MISMATCH ({s}): diff_gt1={d}/{d} ({d:.4}%), max_diff={d}\n",
            .{ label, diff_gt1, total_samples, frac * 100.0, max_diff },
        );
        return error.DemoImageMismatch;
    }
}

fn dumpBmpFailArtifacts(
    alloc: std.mem.Allocator,
    io: std.Io,
    cpu_path: []const u8,
    cpu_bytes: []const u8,
    gpu_bytes: []const u8,
) !void {
    const data_off: usize = std.mem.readInt(u32, cpu_bytes[10..14], .little);
    const width: usize = @intCast(std.mem.readInt(i32, cpu_bytes[18..22], .little));
    const raw_h: i32 = std.mem.readInt(i32, cpu_bytes[22..26], .little);
    const height: usize = @intCast(@abs(raw_h));
    const bpp: u16 = std.mem.readInt(u16, cpu_bytes[28..30], .little);
    if (bpp != 24) return;
    const stride = (width * 3 + 3) & ~@as(usize, 3);

    var ref_arr = try lm.NDArray(F).initFlat(alloc, &.{ 3, height, width });
    defer {
        alloc.free(ref_arr.slice);
        ref_arr.deinit(alloc);
    }
    var gpu_arr = try lm.NDArray(F).initFlat(alloc, &.{ 3, height, width });
    defer {
        alloc.free(gpu_arr.slice);
        gpu_arr.deinit(alloc);
    }
    for (0..height) |rr| {
        const src_row = if (raw_h > 0) (height - 1 - rr) else rr;
        const row_off = data_off + src_row * stride;
        for (0..width) |cc| {
            const px_off = row_off + cc * 3;
            // BMP stores BGR
            ref_arr.set(&.{ 0, rr, cc }, @floatFromInt(cpu_bytes[px_off + 2]));
            ref_arr.set(&.{ 1, rr, cc }, @floatFromInt(cpu_bytes[px_off + 1]));
            ref_arr.set(&.{ 2, rr, cc }, @floatFromInt(cpu_bytes[px_off + 0]));
            gpu_arr.set(&.{ 0, rr, cc }, @floatFromInt(gpu_bytes[px_off + 2]));
            gpu_arr.set(&.{ 1, rr, cc }, @floatFromInt(gpu_bytes[px_off + 1]));
            gpu_arr.set(&.{ 2, rr, cc }, @floatFromInt(gpu_bytes[px_off + 0]));
        }
    }
    const parent = std.fs.path.dirname(cpu_path) orelse "demo";
    const case_name = std.fs.path.basename(parent);
    const stem = std.fs.path.stem(cpu_path);
    try goldcmp.saveFailArtifactsFromPlanes(alloc, io, case_name, stem, &gpu_arr, &ref_arr);
}

fn comparePpmBytes(
    label: []const u8,
    cpu_bytes: []const u8,
    gpu_bytes: []const u8,
    stats: *FileStats,
) !void {
    if (cpu_bytes.len >= 2 and std.mem.eql(u8, cpu_bytes[0..2], "P3")) {
        // ASCII PPM: tokenize header (P3 W H MAXVAL) then compare integer pixel samples.
        var cpu_it = std.mem.tokenizeAny(u8, cpu_bytes, " \t\r\n");
        var gpu_it = std.mem.tokenizeAny(u8, gpu_bytes, " \t\r\n");
        for (0..4) |_| {
            const ct = cpu_it.next() orelse return error.PpmHeaderMismatch;
            const gt = gpu_it.next() orelse return error.PpmHeaderMismatch;
            if (!std.mem.eql(u8, ct, gt)) {
                std.debug.print("\nPPM HEADER MISMATCH ({s}): {s} vs {s}\n", .{ label, ct, gt });
                return error.PpmHeaderMismatch;
            }
        }
        var total_samples: usize = 0;
        var diff_gt: usize = 0;
        var max_diff: u32 = 0;
        while (cpu_it.next()) |ct| {
            const gt = gpu_it.next() orelse return error.PpmSizeMismatch;
            const cv = try std.fmt.parseInt(u32, ct, 10);
            const gv = try std.fmt.parseInt(u32, gt, 10);
            const diff: u32 = if (cv > gv) cv - gv else gv - cv;
            if (diff > max_diff) max_diff = diff;
            if (diff > 2) diff_gt += 1;
            total_samples += 1;
        }
        if (gpu_it.next() != null) return error.PpmSizeMismatch;

        const frac = @as(f64, @floatFromInt(diff_gt)) /
            @as(f64, @floatFromInt(@max(total_samples, 1)));
        if (max_diff > stats.max_pixel_diff) stats.max_pixel_diff = max_diff;
        if (frac > stats.max_mismatch_frac) stats.max_mismatch_frac = frac;
        if (frac > 0.001) {
            std.debug.print(
                "\nPPM MISMATCH ({s}): diff_gt2={d}/{d} ({d:.4}%), max_diff={d}\n",
                .{ label, diff_gt, total_samples, frac * 100.0, max_diff },
            );
            return error.DemoImageMismatch;
        }
        return;
    }

    if (cpu_bytes.len != gpu_bytes.len) {
        std.debug.print(
            "\nPPM SIZE MISMATCH ({s}): cpu={d} gpu={d}\n",
            .{ label, cpu_bytes.len, gpu_bytes.len },
        );
        return error.PpmSizeMismatch;
    }
    var nl_count: usize = 0;
    var data_off: usize = 0;
    for (cpu_bytes, 0..) |byte, ii| {
        if (byte == '\n') {
            nl_count += 1;
            if (nl_count == 3) {
                data_off = ii + 1;
                break;
            }
        }
    }
    const total_samples = cpu_bytes.len - data_off;
    var diff_gt1: usize = 0;
    var max_diff: u32 = 0;
    for (cpu_bytes[data_off..], gpu_bytes[data_off..]) |cb, gb| {
        const diff: u32 = if (cb > gb) cb - gb else gb - cb;
        if (diff > max_diff) max_diff = diff;
        if (diff > 1) diff_gt1 += 1;
    }

    const frac = @as(f64, @floatFromInt(diff_gt1)) / @as(f64, @floatFromInt(@max(total_samples, 1)));
    if (max_diff > stats.max_pixel_diff) stats.max_pixel_diff = max_diff;
    if (frac > stats.max_mismatch_frac) stats.max_mismatch_frac = frac;

    if (frac > 0.001) {
        std.debug.print(
            "\nPPM MISMATCH ({s}): diff_gt1={d}/{d} ({d:.4}%), max_diff={d}\n",
            .{ label, diff_gt1, total_samples, frac * 100.0, max_diff },
        );
        return error.DemoImageMismatch;
    }
}

fn compareTiffFiles(
    alloc: std.mem.Allocator,
    io: std.Io,
    cpu_path: []const u8,
    gpu_path: []const u8,
    stats: *FileStats,
) !void {
    if (tryCompareTiffTyped(u16, 1, alloc, io, cpu_path, gpu_path, stats)) |ok| {
        if (ok) return;
    } else |err| return err;
    if (tryCompareTiffTyped(u8, 1, alloc, io, cpu_path, gpu_path, stats)) |ok| {
        if (ok) return;
    } else |err| return err;
    if (tryCompareTiffTyped(u16, 3, alloc, io, cpu_path, gpu_path, stats)) |ok| {
        if (ok) return;
    } else |err| return err;
    if (tryCompareTiffTyped(u8, 3, alloc, io, cpu_path, gpu_path, stats)) |ok| {
        if (ok) return;
    } else |err| return err;

    std.debug.print("\nUNSUPPORTED TIFF FORMAT: {s}\n", .{cpu_path});
    return error.UnsupportedTiffFormat;
}

fn tryCompareTiffTyped(
    comptime T: type,
    comptime CHANS: usize,
    alloc: std.mem.Allocator,
    io: std.Io,
    cpu_path: []const u8,
    gpu_path: []const u8,
    stats: *FileStats,
) !bool {
    const cpu_tex = luca.imageio.loadImage(T, CHANS, alloc, io, cpu_path, .tiff) catch {
        return false;
    };
    defer cpu_tex.deinit(alloc);

    const gpu_tex = try luca.imageio.loadImage(T, CHANS, alloc, io, gpu_path, .tiff);
    defer gpu_tex.deinit(alloc);

    if (cpu_tex.array.slice.len != gpu_tex.array.slice.len) {
        return error.TiffSizeMismatch;
    }

    const tol_lsb: u32 = if (T == u16) 2 else 1;
    var diff_gt: usize = 0;
    var max_diff: u32 = 0;
    for (cpu_tex.array.slice, gpu_tex.array.slice) |cv, gv| {
        const diff: u32 = if (cv > gv) cv - gv else gv - cv;
        if (diff > max_diff) max_diff = diff;
        if (diff > tol_lsb) diff_gt += 1;
    }

    const total = cpu_tex.array.slice.len;
    const frac = @as(f64, @floatFromInt(diff_gt)) / @as(f64, @floatFromInt(@max(total, 1)));
    if (max_diff > stats.max_pixel_diff) stats.max_pixel_diff = max_diff;
    if (frac > stats.max_mismatch_frac) stats.max_mismatch_frac = frac;

    if (frac > 0.001) {
        var ref_arr = try lm.NDArray(F).initFlat(alloc, &.{ CHANS, cpu_tex.rows_num, cpu_tex.cols_num });
        defer {
            alloc.free(ref_arr.slice);
            ref_arr.deinit(alloc);
        }
        var gpu_arr = try lm.NDArray(F).initFlat(alloc, &.{ CHANS, gpu_tex.rows_num, gpu_tex.cols_num });
        defer {
            alloc.free(gpu_arr.slice);
            gpu_arr.deinit(alloc);
        }
        for (cpu_tex.array.slice, gpu_tex.array.slice, 0..) |cv, gv, ii| {
            ref_arr.slice[ii] = @floatFromInt(cv);
            gpu_arr.slice[ii] = @floatFromInt(gv);
        }
        const parent = std.fs.path.dirname(cpu_path) orelse "demo";
        const case_name = std.fs.path.basename(parent);
        const stem = std.fs.path.stem(cpu_path);
        goldcmp.saveFailArtifactsFromPlanes(alloc, io, case_name, stem, &gpu_arr, &ref_arr) catch {};
        std.debug.print(
            "\nTIFF MISMATCH ({s}): diff_gt_tol={d}/{d} ({d:.4}%), max_diff={d}\n",
            .{ cpu_path, diff_gt, total, frac * 100.0, max_diff },
        );
        return error.DemoImageMismatch;
    }
    return true;
}
