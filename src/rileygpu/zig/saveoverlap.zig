// --------------------------------------------------------------------------------------
// Riley GPU: Asynchronous Disk-Save Overlap Pool
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const luca = @import("luca");
const lm = @import("luca").lagomath;
const buildconfig = @import("buildconfig.zig");
const rasterconfig = @import("rasterconfig.zig");

const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

const SaveSlotState = enum {
    free,
    rendering,
    ready_to_save,
    saving,
};

pub const SaveSlot = struct {
    state: SaveSlotState = .free,
    buf: []F,
    out_dir: std.Io.Dir = undefined,
    camera_idx: usize = 0,
    frame_idx: usize = 0,
    out_chans: usize = 1,
    rows_num: usize = 0,
    cols_num: usize = 0,
    is_rgb: bool = false,
    output_files: []const luca.ImageSaveOpts = &.{},
};

const SaveCoordinator = struct {
    mutex: std.Io.Mutex = .init,
    ready_cond: std.Io.Condition = .init,
    free_cond: std.Io.Condition = .init,
    done_submitting: bool = false,
    first_err: ?anyerror = null,
    slots: []SaveSlot,
    output_name_format: []const u8,

    fn setFirstError(self: *SaveCoordinator, io: std.Io, err: anyerror) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.first_err == null) {
            self.first_err = err;
        }
        self.done_submitting = true;
        self.ready_cond.broadcast(io);
        self.free_cond.broadcast(io);
    }
};

pub const SaveOverlap = struct {
    save_io: std.Io,
    enabled_flag: bool,
    arena: std.heap.ArenaAllocator,
    coordinator: ?*SaveCoordinator = null,
    thread: ?std.Thread = null,

    pub fn initMaybe(
        outer_alloc: std.mem.Allocator,
        save_io: std.Io,
        max_slot_elems: usize,
        config: rasterconfig.RasterConfig,
        is_enabled: bool,
    ) !SaveOverlap {
        var session = SaveOverlap{
            .save_io = save_io,
            .enabled_flag = is_enabled,
            .arena = std.heap.ArenaAllocator.init(outer_alloc),
        };
        if (!is_enabled) {
            return session;
        }
        errdefer session.arena.deinit();

        const alloc = session.arena.allocator();
        const slot_count = @max(@as(usize, 1), config.output.save_frame_buff_count);
        const slots = try alloc.alloc(SaveSlot, slot_count);
        for (slots) |*slot| {
            slot.* = .{
                .buf = try alloc.alloc(F, max_slot_elems),
            };
        }

        const coordinator = try outer_alloc.create(SaveCoordinator);
        errdefer outer_alloc.destroy(coordinator);
        coordinator.* = .{
            .slots = slots,
            .output_name_format = config.output_name_format,
        };
        session.coordinator = coordinator;
        session.thread = try std.Thread.spawn(
            .{},
            saveWorkerLoop,
            .{ outer_alloc, save_io, coordinator },
        );
        return session;
    }

    pub fn deinit(self: *SaveOverlap, outer_alloc: std.mem.Allocator) void {
        if (self.coordinator) |coordinator| {
            coordinator.mutex.lockUncancelable(self.save_io);
            coordinator.done_submitting = true;
            coordinator.ready_cond.broadcast(self.save_io);
            coordinator.free_cond.broadcast(self.save_io);
            coordinator.mutex.unlock(self.save_io);

            if (self.thread) |thread| {
                thread.join();
                self.thread = null;
            }
            outer_alloc.destroy(coordinator);
            self.coordinator = null;
        }
        self.arena.deinit();
    }

    pub fn acquireSlot(self: *SaveOverlap, io: std.Io) !*SaveSlot {
        const coordinator = self.coordinator orelse unreachable;
        coordinator.mutex.lockUncancelable(io);
        defer coordinator.mutex.unlock(io);

        while (true) {
            if (coordinator.first_err) |err| {
                return err;
            }
            for (coordinator.slots) |*slot| {
                if (slot.state == .free) {
                    slot.state = .rendering;
                    return slot;
                }
            }
            coordinator.free_cond.waitUncancelable(io, &coordinator.mutex);
        }
    }

    pub fn submitSlot(
        self: *SaveOverlap,
        io: std.Io,
        slot: *SaveSlot,
        out_dir: std.Io.Dir,
        camera_idx: usize,
        frame_idx: usize,
        out_chans: usize,
        rows_num: usize,
        cols_num: usize,
        is_rgb: bool,
        output_files: []const luca.ImageSaveOpts,
    ) !void {
        const coordinator = self.coordinator orelse unreachable;
        coordinator.mutex.lockUncancelable(io);
        defer coordinator.mutex.unlock(io);

        if (coordinator.first_err) |err| {
            slot.state = .free;
            coordinator.free_cond.signal(io);
            return err;
        }
        slot.out_dir = out_dir;
        slot.camera_idx = camera_idx;
        slot.frame_idx = frame_idx;
        slot.out_chans = out_chans;
        slot.rows_num = rows_num;
        slot.cols_num = cols_num;
        slot.is_rgb = is_rgb;
        slot.output_files = output_files;
        slot.state = .ready_to_save;
        coordinator.ready_cond.signal(io);
    }

    pub fn finishAndCheckError(self: *SaveOverlap, outer_alloc: std.mem.Allocator) !void {
        if (!self.enabled_flag) {
            return;
        }
        const coordinator = self.coordinator orelse return;
        coordinator.mutex.lockUncancelable(self.save_io);
        coordinator.done_submitting = true;
        coordinator.ready_cond.broadcast(self.save_io);
        coordinator.mutex.unlock(self.save_io);

        if (self.thread) |thread| {
            thread.join();
            self.thread = null;
        }
        const err_opt = coordinator.first_err;
        outer_alloc.destroy(coordinator);
        self.coordinator = null;
        if (err_opt) |err| {
            return err;
        }
    }
};

// --------------------------------------------------------------------------------------
// Worker Loop
// --------------------------------------------------------------------------------------

fn saveWorkerLoop(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    coordinator: *SaveCoordinator,
) void {
    while (true) {
        coordinator.mutex.lockUncancelable(io);
        var slot_opt: ?*SaveSlot = null;
        while (slot_opt == null) {
            if (coordinator.first_err != null) {
                coordinator.mutex.unlock(io);
                return;
            }
            for (coordinator.slots) |*slot| {
                if (slot.state == .ready_to_save) {
                    slot.state = .saving;
                    slot_opt = slot;
                    break;
                }
            }
            if (slot_opt != null) {
                break;
            }
            if (coordinator.done_submitting) {
                coordinator.mutex.unlock(io);
                return;
            }
            coordinator.ready_cond.waitUncancelable(io, &coordinator.mutex);
        }
        coordinator.mutex.unlock(io);

        const slot = slot_opt.?;
        const total = slot.out_chans * slot.rows_num * slot.cols_num;
        const dims = [3]usize{ slot.out_chans, slot.rows_num, slot.cols_num };
        var frame_arr = lm.NDArray(F).init(
            outer_alloc,
            slot.buf[0..total],
            dims[0..],
        ) catch |err| {
            coordinator.setFirstError(io, err);
            return;
        };
        defer frame_arr.deinit(outer_alloc);

        luca.imageio.saveImages(
            io,
            slot.out_dir,
            slot.camera_idx,
            slot.frame_idx,
            @intCast(slot.out_chans),
            &frame_arr,
            if (slot.is_rgb) 3 else 1,
            slot.output_files,
            coordinator.output_name_format,
        ) catch |err| {
            coordinator.setFirstError(io, err);
            return;
        };

        coordinator.mutex.lockUncancelable(io);
        slot.state = .free;
        coordinator.free_cond.signal(io);
        coordinator.mutex.unlock(io);
    }
}
