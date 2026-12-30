// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Lagomath Stack Vector
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub fn VecStack(comptime T: type, comptime N: usize) type {
    return struct {
        vec: [N]T,

        const Self = @This();

        pub fn initZeros() Self {
            return .{ .vec = @splat(0) };
        }

        pub fn initSlice(values: []const T) Self {
            std.debug.assert(values.len == N);
            var out: Self = undefined;
            for (0..N) |ii| {
                out.vec[ii] = values[ii];
            }
            return out;
        }

        pub inline fn get(self: Self, index: usize) T {
            return self.vec[index];
        }

        pub inline fn set(self: *Self, index: usize, value: T) void {
            self.vec[index] = value;
        }

        pub fn add(self: Self, other: Self) Self {
            var out: Self = undefined;
            for (0..N) |ii| {
                out.vec[ii] = self.vec[ii] + other.vec[ii];
            }
            return out;
        }

        pub fn sub(self: Self, other: Self) Self {
            var out: Self = undefined;
            for (0..N) |ii| {
                out.vec[ii] = self.vec[ii] - other.vec[ii];
            }
            return out;
        }

        pub fn mulScal(self: Self, scalar: T) Self {
            var out: Self = undefined;
            for (0..N) |ii| {
                out.vec[ii] = self.vec[ii] * scalar;
            }
            return out;
        }

        pub fn dot(self: Self, other: Self) T {
            var accum: T = 0;
            for (0..N) |ii| {
                accum += self.vec[ii] * other.vec[ii];
            }
            return accum;
        }

        pub fn vecLen(self: Self) T {
            return @sqrt(self.dot(self));
        }

        pub fn normalise(self: Self) Self {
            const length = self.vecLen();
            if (length == 0) {
                return Self.initZeros();
            }
            return self.mulScal(1.0 / length);
        }

        pub fn cross(self: Self, other: Self) Self {
            comptime {
                if (N != 3) {
                    @compileError("cross requires a 3-element VecStack");
                }
            }
            return .{
                .vec = .{
                    self.vec[1] * other.vec[2] - self.vec[2] * other.vec[1],
                    self.vec[2] * other.vec[0] - self.vec[0] * other.vec[2],
                    self.vec[0] * other.vec[1] - self.vec[1] * other.vec[0],
                },
            };
        }
    };
}
