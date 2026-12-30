// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Mesh Types
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const lagomath = @import("../lagomath/lagomath.zig");
const fieldtypes = @import("fieldtypes.zig");
const normals = @import("normals.zig");
const shadertypes = @import("shadertypes.zig");
const F = buildconfig.F;

pub const Vec3F = lagomath.VecStack(F, 3);

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const MeshType = enum(u8) {
    tri3 = 0,
    tri3opt = 1,
    tri6 = 2,
    quad4 = 4,
    quad8 = 5,
    quad9 = 6,

    pub inline fn getNodesNum(self: MeshType) usize {
        return switch (self) {
            .tri3, .tri3opt => 3,
            .tri6 => 6,
            .quad4 => 4,
            .quad8 => 8,
            .quad9 => 9,
        };
    }

    pub inline fn isCurved(self: MeshType) bool {
        return switch (self) {
            .tri6, .quad8, .quad9 => true,
            .tri3, .tri3opt, .quad4 => false,
        };
    }

    pub fn fromNodesPerElem(nodes_per_elem: usize) !MeshType {
        return switch (nodes_per_elem) {
            3 => .tri3,
            4 => .quad4,
            6 => .tri6,
            8 => .quad8,
            9 => .quad9,
            else => error.UnsupportedElementType,
        };
    }
};

pub const Coords = struct {
    mat: lagomath.MatView(F),
    mem: []F,

    const Self = @This();

    pub fn init(mem: []F, coords_num: usize) Self {
        std.debug.assert(mem.len == coords_num * 3);
        const mat_coords = lagomath.MatView(F).init(mem, coords_num, 3);
        return .{
            .mat = mat_coords,
            .mem = mem,
        };
    }

    pub fn initAlloc(outer_alloc: std.mem.Allocator, coords_num: usize) !Self {
        const mat_mem = try outer_alloc.alloc(F, coords_num * 3);
        return Self.init(mat_mem, coords_num);
    }

    pub fn deinit(self: *Self, outer_alloc: std.mem.Allocator) void {
        outer_alloc.free(self.mem);
    }

    pub fn getNodesNum(self: *const Self) usize {
        return self.mat.rows_num;
    }

    pub inline fn x(self: *const Self, node_idx: usize) F {
        return self.mat.get(node_idx, 0);
    }

    pub inline fn y(self: *const Self, node_idx: usize) F {
        return self.mat.get(node_idx, 1);
    }

    pub inline fn z(self: *const Self, node_idx: usize) F {
        return self.mat.get(node_idx, 2);
    }

    pub fn getVecSlice(self: *const Self, node_idx: usize) []F {
        return self.mat.getSlice(node_idx);
    }

    pub fn getVec3(self: *const Self, node_idx: usize) Vec3F {
        const vec_slice = self.mat.getSlice(node_idx);
        return Vec3F.initSlice(vec_slice);
    }
};

pub const Connect = struct {
    table: lagomath.MatView(usize),
    table_mem: []usize,

    const Self = @This();

    pub fn init(mem: []usize, elems_num: usize, nodes_per_elem: usize) Self {
        std.debug.assert(mem.len == elems_num * nodes_per_elem);
        const mat_table = lagomath.MatView(usize).init(mem, elems_num, nodes_per_elem);
        return .{
            .table = mat_table,
            .table_mem = mem,
        };
    }

    pub fn initAlloc(
        outer_alloc: std.mem.Allocator,
        elems_num: usize,
        nodes_per_elem: usize,
    ) !Self {
        const mat_mem = try outer_alloc.alloc(usize, elems_num * nodes_per_elem);
        return Self.init(mat_mem, elems_num, nodes_per_elem);
    }

    pub inline fn getElemsNum(self: Self) usize {
        return self.table.rows_num;
    }

    pub inline fn getNodesPerElem(self: Self) usize {
        return self.table.cols_num;
    }

    pub fn deinit(self: *Self, outer_alloc: std.mem.Allocator) void {
        outer_alloc.free(self.table_mem);
    }

    pub fn getElem(self: *const Self, elem_idx: usize) []usize {
        const start_idx = elem_idx * self.getNodesPerElem();
        const end_idx = start_idx + self.getNodesPerElem();
        return self.table_mem[start_idx..end_idx];
    }
};

pub const MeshInput = struct {
    mesh_type: MeshType,
    normals: normals.NormalType = .exact,
    coords: Coords,
    connect: Connect,
    disp: ?fieldtypes.Field = null,
    shaders: shadertypes.MeshShaderSetInput,
};

pub fn ElemNodeCoords(comptime N: usize) type {
    return struct {
        x: [N]F,
        y: [N]F,
        z: [N]F,
    };
}

pub fn gatherElemNodeCoords(
    comptime N: usize,
    coords_nodes: *const Coords,
    connect: *const Connect,
    elem_idx: usize,
) ElemNodeCoords(N) {
    const elem_nodes = connect.getElem(elem_idx);
    var coords_elem: ElemNodeCoords(N) = undefined;
    for (0..N) |nn| {
        const node_idx = elem_nodes[nn];
        coords_elem.x[nn] = coords_nodes.x(node_idx);
        coords_elem.y[nn] = coords_nodes.y(node_idx);
        coords_elem.z[nn] = coords_nodes.z(node_idx);
    }
    return coords_elem;
}
