// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Lagomath NDArray
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub fn NDArray(comptime T: type) type {
    return struct {
        slice: []T,
        dims: []usize,
        strides: []usize,

        const Self = @This();

        pub fn init(
            outer_alloc: std.mem.Allocator,
            mem: []T,
            dims_in: []const usize,
        ) !Self {
            const dims_buf = try outer_alloc.dupe(usize, dims_in);
            errdefer outer_alloc.free(dims_buf);

            const strides_buf = try outer_alloc.alloc(usize, dims_in.len);
            errdefer outer_alloc.free(strides_buf);

            var stride: usize = 1;
            var ii: usize = dims_in.len;
            while (ii > 0) {
                ii -= 1;
                strides_buf[ii] = stride;
                stride *= dims_in[ii];
            }
            std.debug.assert(mem.len == stride);

            return .{
                .slice = mem,
                .dims = dims_buf,
                .strides = strides_buf,
            };
        }

        pub fn initFlat(
            outer_alloc: std.mem.Allocator,
            dims_in: []const usize,
        ) !Self {
            var total_elems: usize = 1;
            for (dims_in) |dim_size| {
                total_elems *= dim_size;
            }
            const mem = try outer_alloc.alloc(T, total_elems);
            errdefer outer_alloc.free(mem);
            @memset(mem, 0);

            return try Self.init(outer_alloc, mem, dims_in);
        }

        pub fn deinit(self: Self, outer_alloc: std.mem.Allocator) void {
            outer_alloc.free(self.dims);
            outer_alloc.free(self.strides);
        }

        pub inline fn flatIdx(self: Self, indices: []const usize) usize {
            std.debug.assert(indices.len == self.dims.len);
            var offset: usize = 0;
            for (indices, 0..) |idx, ii| {
                offset += idx * self.strides[ii];
            }
            return offset;
        }

        pub inline fn get(self: Self, indices: []const usize) T {
            return self.slice[self.flatIdx(indices)];
        }

        pub inline fn set(self: *Self, indices: []const usize, value: T) void {
            self.slice[self.flatIdx(indices)] = value;
        }

        pub inline fn subBase2(self: Self, idx_0: usize, idx_1: usize) usize {
            return idx_0 * self.strides[0] + idx_1 * self.strides[1];
        }
    };
}
