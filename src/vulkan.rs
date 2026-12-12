//! Zero-dependency pure-Rust Vulkan 1.0 Compute Backend + SPIR-V 1.0 Binary Emitter (`v0.23.0`).
//!
//! Dynamically loads the host OS Vulkan loader (`vulkan-1.dll` on Windows, `libvulkan.so.1` on
//! Linux, `libvulkan.1.dylib` on macOS) via raw OS FFI with **0 external crates**, emits spec-valid
//! SPIR-V 1.0 compute shaders directly in memory (no `glslc`/`shaderc`/`naga`), and executes
//! resident `Q4_32` and `Q8_32` quantized matrix-vector multiply shaders on the GPU compute queue.

#[cfg(not(target_arch = "wasm32"))]
use std::ffi::c_void;

// ============================================================================
// 1. Pure-Rust SPIR-V 1.0 Compute Shader Assembler (Zero External Crates)
// ============================================================================
// Emits spec-valid SPIR-V 1.0 (`0x00010000`) using `Uniform` + `BufferBlock`
// storage buffers (universally supported across Vulkan 1.0 / 1.1 / 1.2 / 1.3)
// and 16-byte PushConstants `{ rows, cols_pad, bpr, pad }`.

struct SpvBuilder {
    next_id: u32,
    caps: Vec<u32>,
    ext_imports: Vec<u32>,
    entries: Vec<u32>,
    modes: Vec<u32>,
    decorations: Vec<u32>,
    types_consts: Vec<u32>,
    globals: Vec<u32>,
    code: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            caps: Vec::new(),
            ext_imports: Vec::new(),
            entries: Vec::new(),
            modes: Vec::new(),
            decorations: Vec::new(),
            types_consts: Vec::new(),
            globals: Vec::new(),
            code: Vec::new(),
        }
    }

    fn id(&mut self) -> u32 {
        let v = self.next_id;
        self.next_id += 1;
        v
    }

    fn push_inst(buf: &mut Vec<u32>, op: u16, operands: &[u32]) {
        let word_count = (operands.len() as u32) + 1;
        buf.push((word_count << 16) | (op as u32));
        buf.extend_from_slice(operands);
    }

    fn str_words(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn finish(self) -> Vec<u32> {
        let mut out = Vec::with_capacity(
            5 + self.caps.len()
                + self.ext_imports.len()
                + self.entries.len()
                + self.modes.len()
                + self.decorations.len()
                + self.types_consts.len()
                + self.globals.len()
                + self.code.len(),
        );
        // Magic, Version 1.0, Generator=0, Bound, Schema=0
        out.push(0x0723_0203);
        out.push(0x0001_0000);
        out.push(0);
        out.push(self.next_id);
        out.push(0);
        out.extend_from_slice(&self.caps);
        out.extend_from_slice(&self.ext_imports);
        // OpMemoryModel Logical(0) GLSL450(1)
        Self::push_inst(&mut out, 14, &[0, 1]);
        out.extend_from_slice(&self.entries);
        out.extend_from_slice(&self.modes);
        out.extend_from_slice(&self.decorations);
        out.extend_from_slice(&self.types_consts);
        out.extend_from_slice(&self.globals);
        out.extend_from_slice(&self.code);
        out
    }
}

/// Unified push-constant word count across all Vulkan compute pipelines (10 u32 = 40 bytes <= 128 B min).
const VK_PC_WORDS: usize = 10;
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const VK_PC_BYTES: u32 = (VK_PC_WORDS * 4) as u32;

/// Emit a vectorized (`v4f32` `x` + `v4u32`/`v2u32` `qs`) SPIR-V 1.0 compute shader for quantized matvec:
/// - `kind == 0`: `Q4_32` (`1` `v4u32` = `32` 4-bit nibbles `(nib - 8.0) * scale`, 1 scale/32)
/// - `kind == 1`: `Q8_32` (`2` `v4u32` = `32` signed `i8` bytes `s8 * scale`, 1 scale/32)
/// - `kind == 2`: `I2_256` (`1` `v2u32` = `32` 2-bit ternary codes `(code - 1.0) * scale`, 1 scale/256)
/// - `cooperative == true`: `LocalSize(64,1,1)` = `4` rows × `16` coalesced lanes + `Workgroup` SRAM reduce (`rows.div_ceil(4)` groups).
/// - `cooperative == false`: `LocalSize(64,1,1)` = `64` rows/wg, 0 barriers, ideal for huge-vocab `lm_head` (`rows.div_ceil(64)` groups).
pub fn emit_matvec_spirv_cfg(kind: u32, cooperative: bool) -> Vec<u32> {
    emit_matvec_spirv_full(kind, cooperative, 1)
}

pub fn emit_matvec_batch4_spirv(kind: u32) -> Vec<u32> {
    emit_matvec_spirv_full(kind, true, 4)
}

fn emit_matvec_spirv_full(kind: u32, cooperative: bool, batch: usize) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let is_q4 = kind == 0;
    let is_i2 = kind == 2;

    // OpCapability Shader(1)
    SpvBuilder::push_inst(&mut b.caps, 17, &[1]);

    // Types
    let t_void = b.id();
    let t_fn = b.id();
    let t_bool = b.id();
    let t_u32 = b.id();
    let t_i32 = b.id();
    let t_f32 = b.id();
    let t_v2u32 = b.id();
    let t_v3u32 = b.id();
    let t_v4u32 = b.id();
    let t_v4f32 = b.id();
    let t_qs_elem = if is_i2 { t_v2u32 } else { t_v4u32 };
    let qs_stride = if is_i2 { 8u32 } else { 16u32 };
    let t_rt_qs = b.id();
    let t_rt_f32 = b.id();
    let t_rt_v4f32 = b.id();
    let t_buf_qs = b.id();
    let t_buf_f32 = b.id();
    let t_buf_v4f32 = b.id();
    let t_pc_struct = b.id();

    let c_sh_len = b.id();
    let t_arr_sh = b.id();

    let t_ptr_in_v3u32 = b.id();
    let t_ptr_in_u32 = b.id();
    let t_ptr_uni_buf_qs = b.id();
    let t_ptr_uni_buf_f32 = b.id();
    let t_ptr_uni_buf_v4f32 = b.id();
    let t_ptr_uni_qs = b.id();
    let t_ptr_uni_f32 = b.id();
    let t_ptr_uni_v4f32 = b.id();
    let t_ptr_wg_arr = b.id();
    let t_ptr_wg_f32 = b.id();
    let t_ptr_pc_struct = b.id();
    let t_ptr_pc_u32 = b.id();
    let t_ptr_fn_u32 = b.id();
    let t_ptr_fn_f32 = b.id();

    SpvBuilder::push_inst(&mut b.types_consts, 19, &[t_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 33, &[t_fn, t_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 20, &[t_bool]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[t_u32, 32, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[t_i32, 32, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 22, &[t_f32, 32]);
    SpvBuilder::push_inst(&mut b.types_consts, 23, &[t_v2u32, t_u32, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 23, &[t_v3u32, t_u32, 3]);
    SpvBuilder::push_inst(&mut b.types_consts, 23, &[t_v4u32, t_u32, 4]);
    SpvBuilder::push_inst(&mut b.types_consts, 23, &[t_v4f32, t_f32, 4]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_sh_len, (64 * batch) as u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 28, &[t_arr_sh, t_f32, c_sh_len]);
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_qs, t_qs_elem]);
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_f32, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_v4f32, t_v4f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_qs, t_rt_qs]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_f32, t_rt_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_v4f32, t_rt_v4f32]);
    let mut pc_fields = vec![t_pc_struct];
    for _ in 0..VK_PC_WORDS {
        pc_fields.push(t_u32);
    }
    SpvBuilder::push_inst(&mut b.types_consts, 30, &pc_fields);

    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_v3u32, 1, t_v3u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_u32, 1, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf_qs, 2, t_buf_qs]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf_f32, 2, t_buf_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf_v4f32, 2, t_buf_v4f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_qs, 2, t_qs_elem]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_f32, 2, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_v4f32, 2, t_v4f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_wg_arr, 4, t_arr_sh]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_wg_f32, 4, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc_struct, 9, t_pc_struct]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc_u32, 9, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_u32, 7, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_f32, 7, t_f32]);

    let c_u0 = b.id();
    let c_u1 = b.id();
    let c_u2 = b.id();
    let c_u3 = b.id();
    let c_u4 = b.id();
    let c_u7 = b.id();
    let c_u8 = b.id();
    let c_u15 = b.id();
    let c_u16 = b.id();
    let c_sem_wg = b.id();
    let c_i0 = b.id();
    let c_i1 = b.id();
    let c_i2 = b.id();
    let c_i3 = b.id();
    let c_f0 = b.id();
    let c_f1 = b.id();
    let c_f8 = b.id();
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u0, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u1, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u2, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u3, 3]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u4, 4]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u7, 7]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u8, 8]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u15, 15]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u16, 16]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_sem_wg, 0x108]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i0, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i1, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i2, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i3, 3]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_f0, 0.0f32.to_bits()]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_f1, 1.0f32.to_bits()]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_f8, 8.0f32.to_bits()]);

    let mut sh_tok_offs = Vec::with_capacity(batch);
    for t in 0..batch {
        let c = b.id();
        SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c, (t * 64) as u32]);
        sh_tok_offs.push(c);
    }

    let elems_per_word = if is_i2 { 16u32 } else if is_q4 { 8u32 } else { 4u32 };
    let bit_width = if is_i2 { 2u32 } else if is_q4 { 4u32 } else { 8u32 };
    let mut bit_offs = Vec::new();
    for k in 0..elems_per_word {
        let bo = b.id();
        SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, bo, k * bit_width]);
        bit_offs.push(bo);
    }
    let mut u_consts = Vec::with_capacity(16);
    for l in 0..16u32 {
        let lc = b.id();
        SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, lc, l]);
        u_consts.push(lc);
    }

    // Global variables
    let v_gid = b.id();
    let v_lid = b.id();
    let v_wgid = b.id();
    let v_qs = b.id();
    let v_scales = b.id();
    let v_x = b.id();
    let v_y = b.id();
    let v_pc = b.id();
    let v_sh = b.id();
    let fn_main = b.id();

    if cooperative {
        SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_in_v3u32, v_lid, 1]);
        SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_in_v3u32, v_wgid, 1]);
    } else {
        SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_in_v3u32, v_gid, 1]);
    }
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_qs, v_qs, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_f32, v_scales, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_v4f32, v_x, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_f32, v_y, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_pc_struct, v_pc, 9]);
    if cooperative {
        SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_wg_arr, v_sh, 4]);
    }

    let mut ep = vec![5, fn_main];
    ep.extend_from_slice(&SpvBuilder::str_words("main"));
    if cooperative {
        ep.push(v_lid);
        ep.push(v_wgid);
    } else {
        ep.push(v_gid);
    }
    SpvBuilder::push_inst(&mut b.entries, 15, &ep);
    SpvBuilder::push_inst(&mut b.modes, 16, &[fn_main, 17, 64, 1, 1]);

    // Decorations
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_qs, 6, qs_stride]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_f32, 6, 4]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_v4f32, 6, 16]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_qs, 3]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_f32, 3]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_v4f32, 3]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_qs, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_f32, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_v4f32, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_pc_struct, 2]);
    for m in 0..(VK_PC_WORDS as u32) {
        SpvBuilder::push_inst(&mut b.decorations, 72, &[t_pc_struct, m, 35, m * 4]);
    }
    if cooperative {
        SpvBuilder::push_inst(&mut b.decorations, 71, &[v_lid, 11, 27]);
        SpvBuilder::push_inst(&mut b.decorations, 71, &[v_wgid, 11, 26]);
    } else {
        SpvBuilder::push_inst(&mut b.decorations, 71, &[v_gid, 11, 28]);
    }
    for (idx, var) in [v_qs, v_scales, v_x, v_y].iter().enumerate() {
        SpvBuilder::push_inst(&mut b.decorations, 71, &[*var, 34, 0]);
        SpvBuilder::push_inst(&mut b.decorations, 71, &[*var, 33, idx as u32]);
    }

    // Function body
    let lbl_entry = b.id();
    let lbl_in_bounds = b.id();
    let lbl_after_work = b.id();
    let lbl_blk_hdr = b.id();
    let lbl_blk_body = b.id();
    let lbl_blk_cont = b.id();
    let lbl_blk_end = b.id();
    let lbl_write_out = b.id();
    let lbl_done = b.id();

    let var_accs: Vec<u32> = (0..batch).map(|_| b.id()).collect();
    let var_blk = b.id();

    SpvBuilder::push_inst(&mut b.code, 54, &[t_void, fn_main, 0, t_fn]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_entry]);

    for &va in &var_accs {
        SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_f32, va, 7]);
    }
    SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_u32, var_blk, 7]);

    let (r, lid, row_local, lane) = if cooperative {
        let p_lid = b.id();
        let lid = b.id();
        let p_wgx = b.id();
        let wgx = b.id();
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_in_u32, p_lid, v_lid, c_u0]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, lid, p_lid]);
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_in_u32, p_wgx, v_wgid, c_u0]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, wgx, p_wgx]);
        let row_local = b.id();
        let lane = b.id();
        let wg_rbase = b.id();
        let r = b.id();
        SpvBuilder::push_inst(&mut b.code, 194, &[t_u32, row_local, lid, c_u4]);
        SpvBuilder::push_inst(&mut b.code, 199, &[t_u32, lane, lid, c_u15]);
        SpvBuilder::push_inst(&mut b.code, 196, &[t_u32, wg_rbase, wgx, c_u2]);
        SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, r, wg_rbase, row_local]);
        (r, lid, row_local, lane)
    } else {
        let p_gidx = b.id();
        let r = b.id();
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_in_u32, p_gidx, v_gid, c_u0]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, r, p_gidx]);
        (r, 0, 0, 0)
    };

    let p_rows = b.id();
    let rows = b.id();
    let p_bpr = b.id();
    let bpr = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_rows, v_pc, c_i0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, rows, p_rows]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_bpr, v_pc, c_i2]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, bpr, p_bpr]);

    let x_v4_stride = if batch > 1 {
        let p_cp = b.id();
        let cp = b.id();
        let xs = b.id();
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_cp, v_pc, c_i1]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, cp, p_cp]);
        SpvBuilder::push_inst(&mut b.code, 194, &[t_u32, xs, cp, c_u2]);
        xs
    } else {
        0
    };

    for &va in &var_accs {
        SpvBuilder::push_inst(&mut b.code, 62, &[va, c_f0]);
    }

    let r_valid = b.id();
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, r_valid, r, rows]);
    SpvBuilder::push_inst(&mut b.code, 247, &[lbl_after_work, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[r_valid, lbl_in_bounds, lbl_after_work]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_in_bounds]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_blk, if cooperative { lane } else { c_u0 }]);
    let row_blk_base = b.id();
    SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, row_blk_base, r, bpr]);
    let row_sb_base = if is_i2 {
        let bpr_p7 = b.id();
        let sbpr = b.id();
        let rsb = b.id();
        SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, bpr_p7, bpr, c_u7]);
        SpvBuilder::push_inst(&mut b.code, 194, &[t_u32, sbpr, bpr_p7, c_u3]);
        SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, rsb, r, sbpr]);
        rsb
    } else {
        0
    };
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_blk_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_blk_hdr]);
    let blk = b.id();
    let cmp_blk = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, blk, var_blk]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_blk, blk, bpr]);
    SpvBuilder::push_inst(&mut b.code, 246, &[lbl_blk_end, lbl_blk_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_blk, lbl_blk_body, lbl_blk_end]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_blk_body]);
    let blk_idx = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, blk_idx, row_blk_base, blk]);
    let sc_idx = if is_i2 {
        let sb = b.id();
        let si = b.id();
        SpvBuilder::push_inst(&mut b.code, 194, &[t_u32, sb, blk, c_u3]);
        SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, si, row_sb_base, sb]);
        si
    } else {
        blk_idx
    };
    let p_sc = b.id();
    let sc = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_sc, v_scales, c_i0, sc_idx]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, sc, p_sc]);

    let x4_base = b.id();
    SpvBuilder::push_inst(&mut b.code, 196, &[t_u32, x4_base, blk, c_u3]);
    let mut x4_tok_bases = vec![x4_base];
    for t in 1..batch {
        let prev = x4_tok_bases[t - 1];
        let next = b.id();
        SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, next, prev, x_v4_stride]);
        x4_tok_bases.push(next);
    }

    // Issue all 8 v4f32 x loads upfront for batch==1 (hides latency behind qs loads -> 63.6 GMAC/s!)
    let mut x_vecs_b1 = Vec::new();
    if batch == 1 {
        x_vecs_b1.reserve(8);
        for q in 0..8usize {
            let xi = b.id();
            let px = b.id();
            let xv = b.id();
            SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, xi, x4_base, u_consts[q]]);
            SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_v4f32, px, v_x, c_i0, xi]);
            SpvBuilder::push_inst(&mut b.code, 61, &[t_v4f32, xv, px]);
            x_vecs_b1.push(xv);
        }
    }

    let mut words = Vec::new();
    if is_i2 {
        let pq = b.id();
        let qv = b.id();
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_qs, pq, v_qs, c_i0, blk_idx]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_v2u32, qv, pq]);
        for c in 0..2u32 {
            let w = b.id();
            SpvBuilder::push_inst(&mut b.code, 81, &[t_u32, w, qv, c]);
            words.push(w);
        }
    } else if is_q4 {
        let pq = b.id();
        let qv = b.id();
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_qs, pq, v_qs, c_i0, blk_idx]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_v4u32, qv, pq]);
        for c in 0..4u32 {
            let w = b.id();
            SpvBuilder::push_inst(&mut b.code, 81, &[t_u32, w, qv, c]);
            words.push(w);
        }
    } else {
        let qbase = b.id();
        SpvBuilder::push_inst(&mut b.code, 196, &[t_u32, qbase, blk_idx, c_u1]);
        for half_q in 0..2usize {
            let qi = b.id();
            let pq = b.id();
            let qv = b.id();
            SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, qi, qbase, u_consts[half_q]]);
            SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_qs, pq, v_qs, c_i0, qi]);
            SpvBuilder::push_inst(&mut b.code, 61, &[t_v4u32, qv, pq]);
            for c in 0..4u32 {
                let w = b.id();
                SpvBuilder::push_inst(&mut b.code, 81, &[t_u32, w, qv, c]);
                words.push(w);
            }
        }
    }

    // Native hardware OpBitFieldUExtract / OpBitFieldSExtract (1-cycle BFE on Adreno/NVIDIA/AMD!) + OpDot
    let width_c = if is_i2 { c_u2 } else if is_q4 { c_u4 } else { c_u8 };
    let mut bsums = vec![c_f0; batch];
    for q in 0..8usize {
        let mut w_lanes = [0u32; 4];
        for lane4 in 0..4usize {
            let elem = q * 4 + lane4;
            let wi = elem / (elems_per_word as usize);
            let k = elem % (elems_per_word as usize);
            let word = words[wi];
            w_lanes[lane4] = if is_i2 {
                let code = b.id();
                let cf = b.id();
                let wf = b.id();
                SpvBuilder::push_inst(&mut b.code, 203, &[t_u32, code, word, bit_offs[k], width_c]);
                SpvBuilder::push_inst(&mut b.code, 112, &[t_f32, cf, code]);
                SpvBuilder::push_inst(&mut b.code, 131, &[t_f32, wf, cf, c_f1]);
                wf
            } else if is_q4 {
                let nib = b.id();
                let nf = b.id();
                let wf = b.id();
                SpvBuilder::push_inst(&mut b.code, 203, &[t_u32, nib, word, bit_offs[k], width_c]);
                SpvBuilder::push_inst(&mut b.code, 112, &[t_f32, nf, nib]);
                SpvBuilder::push_inst(&mut b.code, 131, &[t_f32, wf, nf, c_f8]);
                wf
            } else {
                let wi32 = b.id();
                let s8 = b.id();
                let wf = b.id();
                SpvBuilder::push_inst(&mut b.code, 124, &[t_i32, wi32, word]);
                SpvBuilder::push_inst(&mut b.code, 202, &[t_i32, s8, wi32, bit_offs[k], width_c]);
                SpvBuilder::push_inst(&mut b.code, 111, &[t_f32, wf, s8]);
                wf
            };
        }
        let wv4 = b.id();
        SpvBuilder::push_inst(&mut b.code, 80, &[t_v4f32, wv4, w_lanes[0], w_lanes[1], w_lanes[2], w_lanes[3]]);
        for t in 0..batch {
            let xv = if batch == 1 {
                x_vecs_b1[q]
            } else {
                let xi = b.id();
                let px = b.id();
                let xv = b.id();
                SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, xi, x4_tok_bases[t], u_consts[q]]);
                SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_v4f32, px, v_x, c_i0, xi]);
                SpvBuilder::push_inst(&mut b.code, 61, &[t_v4f32, xv, px]);
                xv
            };
            let dp = b.id();
            SpvBuilder::push_inst(&mut b.code, 148, &[t_f32, dp, wv4, xv]);
            if q == 0 {
                bsums[t] = dp;
            } else {
                let ns = b.id();
                SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, ns, bsums[t], dp]);
                bsums[t] = ns;
            }
        }
    }

    for t in 0..batch {
        let scaled = b.id();
        let acc_old = b.id();
        let acc_new = b.id();
        SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, scaled, bsums[t], sc]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, acc_old, var_accs[t]]);
        SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, acc_new, acc_old, scaled]);
        SpvBuilder::push_inst(&mut b.code, 62, &[var_accs[t], acc_new]);
    }
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_blk_cont]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_blk_cont]);
    let blk_next = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, blk_next, blk, if cooperative { c_u16 } else { c_u1 }]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_blk, blk_next]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_blk_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_blk_end]);
    if !cooperative {
        let p_yoff = b.id();
        let y_off = b.id();
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_yoff, v_pc, c_i3]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, y_off, p_yoff]);
        for t in 0..batch {
            let acc_out = b.id();
            let y_base = if t == 0 {
                y_off
            } else {
                let to = b.id();
                let yb = b.id();
                SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, to, u_consts[t], rows]);
                SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, yb, y_off, to]);
                yb
            };
            let y_idx = b.id();
            let p_yr = b.id();
            SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, acc_out, var_accs[t]]);
            SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, y_idx, y_base, r]);
            SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_yr, v_y, c_i0, y_idx]);
            SpvBuilder::push_inst(&mut b.code, 62, &[p_yr, acc_out]);
        }
    }
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_after_work]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_after_work]);
    if cooperative {
        for t in 0..batch {
            let acc_part = b.id();
            let sh_idx = if t == 0 {
                lid
            } else {
                let si = b.id();
                SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, si, sh_tok_offs[t], lid]);
                si
            };
            let p_sh_me = b.id();
            SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, acc_part, var_accs[t]]);
            SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_sh_me, v_sh, sh_idx]);
            SpvBuilder::push_inst(&mut b.code, 62, &[p_sh_me, acc_part]);
        }
        SpvBuilder::push_inst(&mut b.code, 224, &[c_u2, c_u2, c_sem_wg]);

        let is_lane0 = b.id();
        let do_write = b.id();
        SpvBuilder::push_inst(&mut b.code, 170, &[t_bool, is_lane0, lane, c_u0]);
        SpvBuilder::push_inst(&mut b.code, 167, &[t_bool, do_write, is_lane0, r_valid]);
        SpvBuilder::push_inst(&mut b.code, 247, &[lbl_done, 0]);
        SpvBuilder::push_inst(&mut b.code, 250, &[do_write, lbl_write_out, lbl_done]);

        SpvBuilder::push_inst(&mut b.code, 248, &[lbl_write_out]);
        let sh_row = b.id();
        SpvBuilder::push_inst(&mut b.code, 196, &[t_u32, sh_row, row_local, c_u4]);
        let p_yoff = b.id();
        let y_off = b.id();
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_yoff, v_pc, c_i3]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, y_off, p_yoff]);
        for t in 0..batch {
            let sh_base = if t == 0 {
                sh_row
            } else {
                let sb = b.id();
                SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, sb, sh_tok_offs[t], sh_row]);
                sb
            };
            let p_s0 = b.id();
            let mut sum_id = b.id();
            SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_s0, v_sh, sh_base]);
            SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, sum_id, p_s0]);
            for l in 1..16usize {
                let si = b.id();
                let ps = b.id();
                let sv = b.id();
                let ns = b.id();
                SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, si, sh_base, u_consts[l]]);
                SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, ps, v_sh, si]);
                SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, sv, ps]);
                SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, ns, sum_id, sv]);
                sum_id = ns;
            }
            let y_base = if t == 0 {
                y_off
            } else {
                let to = b.id();
                let yb = b.id();
                SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, to, u_consts[t], rows]);
                SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, yb, y_off, to]);
                yb
            };
            let y_idx = b.id();
            let p_yr = b.id();
            SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, y_idx, y_base, r]);
            SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_yr, v_y, c_i0, y_idx]);
            SpvBuilder::push_inst(&mut b.code, 62, &[p_yr, sum_id]);
        }
        SpvBuilder::push_inst(&mut b.code, 249, &[lbl_done]);

        SpvBuilder::push_inst(&mut b.code, 248, &[lbl_done]);
    }
    SpvBuilder::push_inst(&mut b.code, 253, &[]);
    SpvBuilder::push_inst(&mut b.code, 56, &[]);

    b.finish()
}

pub fn emit_matvec_spirv_kind(kind: u32) -> Vec<u32> {
    emit_matvec_spirv_cfg(kind, true)
}

pub fn emit_matvec_spirv(is_q4: bool) -> Vec<u32> {
    emit_matvec_spirv_cfg(if is_q4 { 0 } else { 1 }, true)
}

/// Reusable SPIR-V 1.0 compute shader scaffolding for `f32[]` 4-binding shaders + `GLSL.std.450`.
struct SpvF32Shader {
    b: SpvBuilder,
    ext_glsl: u32,
    t_void: u32,
    t_fn: u32,
    t_bool: u32,
    t_u32: u32,
    t_f32: u32,
    t_ptr_in_u32: u32,
    t_ptr_uni_f32: u32,
    t_ptr_pc_u32: u32,
    t_ptr_fn_f32: u32,
    c_u0: u32,
    c_i0: u32,
    v_gid: u32,
    v_bufs: [u32; 4],
    v_pc: u32,
    fn_main: u32,
    pc_idx_consts: Vec<u32>,
}

impl SpvF32Shader {
    fn new(local_x: u32) -> Self {
        let mut b = SpvBuilder::new();
        // OpCapability Shader(1)
        SpvBuilder::push_inst(&mut b.caps, 17, &[1]);
        // OpExtInstImport "GLSL.std.450"
        let ext_glsl = b.id();
        let mut imp = vec![ext_glsl];
        imp.extend_from_slice(&SpvBuilder::str_words("GLSL.std.450"));
        SpvBuilder::push_inst(&mut b.ext_imports, 11, &imp);

        let t_void = b.id();
        let t_fn = b.id();
        let t_bool = b.id();
        let t_u32 = b.id();
        let t_i32 = b.id();
        let t_f32 = b.id();
        let t_v3u32 = b.id();
        let t_rt_f32 = b.id();
        let t_buf_f32 = b.id();
        let t_pc_struct = b.id();

        let t_ptr_in_v3u32 = b.id();
        let t_ptr_in_u32 = b.id();
        let t_ptr_uni_buf_f32 = b.id();
        let t_ptr_uni_f32 = b.id();
        let t_ptr_pc_struct = b.id();
        let t_ptr_pc_u32 = b.id();
        let t_ptr_fn_u32 = b.id();
        let t_ptr_fn_f32 = b.id();

        SpvBuilder::push_inst(&mut b.types_consts, 19, &[t_void]);
        SpvBuilder::push_inst(&mut b.types_consts, 33, &[t_fn, t_void]);
        SpvBuilder::push_inst(&mut b.types_consts, 20, &[t_bool]);
        SpvBuilder::push_inst(&mut b.types_consts, 21, &[t_u32, 32, 0]);
        SpvBuilder::push_inst(&mut b.types_consts, 21, &[t_i32, 32, 1]);
        SpvBuilder::push_inst(&mut b.types_consts, 22, &[t_f32, 32]);
        SpvBuilder::push_inst(&mut b.types_consts, 23, &[t_v3u32, t_u32, 3]);
        SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_f32, t_f32]);
        SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_f32, t_rt_f32]);
        let mut pc_fields = vec![t_pc_struct];
        for _ in 0..VK_PC_WORDS {
            pc_fields.push(t_u32);
        }
        SpvBuilder::push_inst(&mut b.types_consts, 30, &pc_fields);

        SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_v3u32, 1, t_v3u32]);
        SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_u32, 1, t_u32]);
        SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf_f32, 2, t_buf_f32]);
        SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_f32, 2, t_f32]);
        SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc_struct, 9, t_pc_struct]);
        SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc_u32, 9, t_u32]);
        SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_u32, 7, t_u32]);
        SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_f32, 7, t_f32]);

        let c_u0 = b.id();
        SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u0, 0]);
        let mut pc_idx_consts = Vec::with_capacity(VK_PC_WORDS);
        for m in 0..(VK_PC_WORDS as u32) {
            let cid = b.id();
            SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, cid, m]);
            pc_idx_consts.push(cid);
        }
        let c_i0 = pc_idx_consts[0];

        let v_gid = b.id();
        let v_bufs = [b.id(), b.id(), b.id(), b.id()];
        let v_pc = b.id();
        let fn_main = b.id();

        SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_in_v3u32, v_gid, 1]);
        for &vb in &v_bufs {
            SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_f32, vb, 2]);
        }
        SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_pc_struct, v_pc, 9]);

        let mut ep = vec![5, fn_main];
        ep.extend_from_slice(&SpvBuilder::str_words("main"));
        ep.push(v_gid);
        SpvBuilder::push_inst(&mut b.entries, 15, &ep);
        SpvBuilder::push_inst(&mut b.modes, 16, &[fn_main, 17, local_x, 1, 1]);

        SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_f32, 6, 4]);
        SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_f32, 3]);
        SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_f32, 0, 35, 0]);
        SpvBuilder::push_inst(&mut b.decorations, 71, &[t_pc_struct, 2]);
        for m in 0..(VK_PC_WORDS as u32) {
            SpvBuilder::push_inst(&mut b.decorations, 72, &[t_pc_struct, m, 35, m * 4]);
        }
        SpvBuilder::push_inst(&mut b.decorations, 71, &[v_gid, 11, 28]);
        for (idx, &vb) in v_bufs.iter().enumerate() {
            SpvBuilder::push_inst(&mut b.decorations, 71, &[vb, 34, 0]);
            SpvBuilder::push_inst(&mut b.decorations, 71, &[vb, 33, idx as u32]);
        }

        Self {
            b,
            ext_glsl,
            t_void,
            t_fn,
            t_bool,
            t_u32,
            t_f32,
            t_ptr_in_u32,
            t_ptr_uni_f32,
            t_ptr_pc_u32,
            t_ptr_fn_f32,
            c_u0,
            c_i0,
            v_gid,
            v_bufs,
            v_pc,
            fn_main,
            pc_idx_consts,
        }
    }

    fn const_u32(&mut self, v: u32) -> u32 {
        let id = self.b.id();
        SpvBuilder::push_inst(&mut self.b.types_consts, 43, &[self.t_u32, id, v]);
        id
    }

    fn const_f32(&mut self, v: f32) -> u32 {
        let id = self.b.id();
        SpvBuilder::push_inst(&mut self.b.types_consts, 43, &[self.t_f32, id, v.to_bits()]);
        id
    }

    fn begin_main(&mut self) -> u32 {
        let entry = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, 54, &[self.t_void, self.fn_main, 0, self.t_fn]);
        SpvBuilder::push_inst(&mut self.b.code, 248, &[entry]);
        entry
    }

    fn fn_var_f32(&mut self) -> u32 {
        let v = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, 59, &[self.t_ptr_fn_f32, v, 7]);
        v
    }

    fn label(&mut self, id: u32) {
        SpvBuilder::push_inst(&mut self.b.code, 248, &[id]);
    }

    fn load_gid_x(&mut self) -> u32 {
        let p = self.b.id();
        let v = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, 65, &[self.t_ptr_in_u32, p, self.v_gid, self.c_u0]);
        SpvBuilder::push_inst(&mut self.b.code, 61, &[self.t_u32, v, p]);
        v
    }

    fn load_pc_u32(&mut self, idx: usize) -> u32 {
        let p = self.b.id();
        let v = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, 65, &[self.t_ptr_pc_u32, p, self.v_pc, self.pc_idx_consts[idx]]);
        SpvBuilder::push_inst(&mut self.b.code, 61, &[self.t_u32, v, p]);
        v
    }

    fn load_pc_f32(&mut self, idx: usize) -> u32 {
        let u = self.load_pc_u32(idx);
        let f = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, 124, &[self.t_f32, f, u]); // OpBitcast
        f
    }

    fn load_buf(&mut self, bidx: usize, elem_u32: u32) -> u32 {
        let p = self.b.id();
        let v = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, 65, &[self.t_ptr_uni_f32, p, self.v_bufs[bidx], self.c_i0, elem_u32]);
        SpvBuilder::push_inst(&mut self.b.code, 61, &[self.t_f32, v, p]);
        v
    }

    fn store_buf(&mut self, bidx: usize, elem_u32: u32, val: u32) {
        let p = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, 65, &[self.t_ptr_uni_f32, p, self.v_bufs[bidx], self.c_i0, elem_u32]);
        SpvBuilder::push_inst(&mut self.b.code, 62, &[p, val]);
    }

    fn load_var_f32(&mut self, var: u32) -> u32 {
        let v = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, 61, &[self.t_f32, v, var]);
        v
    }

    fn store_var(&mut self, var: u32, val: u32) {
        SpvBuilder::push_inst(&mut self.b.code, 62, &[var, val]);
    }

    fn op1(&mut self, op: u16, ty: u32, a: u32) -> u32 {
        let r = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, op, &[ty, r, a]);
        r
    }

    fn op2(&mut self, op: u16, ty: u32, a: u32, b: u32) -> u32 {
        let r = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, op, &[ty, r, a, b]);
        r
    }

    fn glsl1(&mut self, ext_op: u32, a: u32) -> u32 {
        let r = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, 12, &[self.t_f32, r, self.ext_glsl, ext_op, a]);
        r
    }

    fn glsl2(&mut self, ext_op: u32, a: u32, b: u32) -> u32 {
        let r = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, 12, &[self.t_f32, r, self.ext_glsl, ext_op, a, b]);
        r
    }

    fn guard_oob_return(&mut self, idx: u32, limit: u32) {
        let cmp = self.op2(174, self.t_bool, idx, limit); // OpUGreaterThanEqual
        let lbl_ret = self.b.id();
        let lbl_ok = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, 247, &[lbl_ok, 0]);
        SpvBuilder::push_inst(&mut self.b.code, 250, &[cmp, lbl_ret, lbl_ok]);
        self.label(lbl_ret);
        SpvBuilder::push_inst(&mut self.b.code, 253, &[]);
        self.label(lbl_ok);
    }

    fn finish_main(mut self) -> Vec<u32> {
        SpvBuilder::push_inst(&mut self.b.code, 253, &[]);
        SpvBuilder::push_inst(&mut self.b.code, 56, &[]);
        self.b.finish()
    }
}

/// Emit SPIR-V 1.0 parallel 64-thread workgroup RMSNorm shader (1 workgroup per head).
/// Bindings: `0: src`, `1: weight`, `2: dst`. Push constants: `pc0=n_heads, pc1=head_dim, pc2=eps_bits`.
/// Dispatch grid: `(n_heads, 1, 1)` (`LocalSize(64, 1, 1)`).
pub fn emit_rmsnorm_spirv() -> Vec<u32> {
    emit_rmsnorm_spirv_inner(false)
}

/// Emit SPIR-V 1.0 **Fused Residual-Add + RMSNorm** shader (1 workgroup per token, 64 threads):
/// `x[base+i] += proj[base+i] * rs; dst[base+i] = x[base+i] * rsqrt(mean(x^2)+eps) * w[i]`.
/// Eliminates 1 dispatch + 1 full GPU pipeline barrier per sublayer (~60-64 barriers/token!).
/// Bindings: `0: x (in/out)`, `1: proj`, `2: weight`, `3: dst`.
/// Push constants: `pc0=n_tokens, pc1=d, pc2=eps_bits, pc3=rs_bits`.
pub fn emit_res_add_rmsnorm_spirv() -> Vec<u32> {
    emit_rmsnorm_spirv_inner(true)
}

fn emit_rmsnorm_spirv_inner(fused_res: bool) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    SpvBuilder::push_inst(&mut b.caps, 17, &[1]);
    let ext_glsl = b.id();
    let mut imp = vec![ext_glsl];
    imp.extend_from_slice(&SpvBuilder::str_words("GLSL.std.450"));
    SpvBuilder::push_inst(&mut b.ext_imports, 11, &imp);

    let t_void = b.id();
    let t_fn = b.id();
    let t_bool = b.id();
    let t_u32 = b.id();
    let t_i32 = b.id();
    let t_f32 = b.id();
    let t_v3u32 = b.id();
    let c_u64 = b.id();
    let t_arr64 = b.id();
    let t_rt_f32 = b.id();
    let t_buf_f32 = b.id();
    let t_pc = b.id();

    let t_ptr_in_v3 = b.id();
    let t_ptr_in_u32 = b.id();
    let t_ptr_uni_buf = b.id();
    let t_ptr_uni_f32 = b.id();
    let t_ptr_wg_arr = b.id();
    let t_ptr_wg_f32 = b.id();
    let t_ptr_pc = b.id();
    let t_ptr_pc_u32 = b.id();
    let t_ptr_fn_u32 = b.id();
    let t_ptr_fn_f32 = b.id();

    SpvBuilder::push_inst(&mut b.types_consts, 19, &[t_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 33, &[t_fn, t_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 20, &[t_bool]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[t_u32, 32, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[t_i32, 32, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 22, &[t_f32, 32]);
    SpvBuilder::push_inst(&mut b.types_consts, 23, &[t_v3u32, t_u32, 3]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u64, 64]);
    SpvBuilder::push_inst(&mut b.types_consts, 28, &[t_arr64, t_f32, c_u64]);
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_f32, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_f32, t_rt_f32]);
    let mut pc_fields = vec![t_pc];
    for _ in 0..VK_PC_WORDS {
        pc_fields.push(t_u32);
    }
    SpvBuilder::push_inst(&mut b.types_consts, 30, &pc_fields);

    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_v3, 1, t_v3u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_u32, 1, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf, 2, t_buf_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_f32, 2, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_wg_arr, 4, t_arr64]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_wg_f32, 4, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc, 9, t_pc]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc_u32, 9, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_u32, 7, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_f32, 7, t_f32]);

    let c_u0 = b.id();
    let c_u1 = b.id();
    let c_u2 = b.id();
    let c_sem = b.id();
    let c_i0 = b.id();
    let c_i1 = b.id();
    let c_i2 = b.id();
    let c_i3 = b.id();
    let c_f0 = b.id();
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u0, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u1, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u2, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_sem, 0x108]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i0, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i1, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i2, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i3, 3]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_f0, 0.0f32.to_bits()]);

    let v_lid = b.id();
    let v_wgid = b.id();
    let v_bufs = [b.id(), b.id(), b.id(), b.id()];
    let v_pc = b.id();
    let v_sh = b.id();
    let fn_main = b.id();

    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_in_v3, v_lid, 1]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_in_v3, v_wgid, 1]);
    for &vb in &v_bufs {
        SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf, vb, 2]);
    }
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_pc, v_pc, 9]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_wg_arr, v_sh, 4]);

    let mut ep = vec![5, fn_main];
    ep.extend_from_slice(&SpvBuilder::str_words("main"));
    ep.push(v_lid);
    ep.push(v_wgid);
    SpvBuilder::push_inst(&mut b.entries, 15, &ep);
    SpvBuilder::push_inst(&mut b.modes, 16, &[fn_main, 17, 64, 1, 1]);

    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_f32, 6, 4]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_f32, 3]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_f32, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_pc, 2]);
    for m in 0..(VK_PC_WORDS as u32) {
        SpvBuilder::push_inst(&mut b.decorations, 72, &[t_pc, m, 35, m * 4]);
    }
    SpvBuilder::push_inst(&mut b.decorations, 71, &[v_lid, 11, 27]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[v_wgid, 11, 26]);
    for (idx, &vb) in v_bufs.iter().enumerate() {
        SpvBuilder::push_inst(&mut b.decorations, 71, &[vb, 34, 0]);
        SpvBuilder::push_inst(&mut b.decorations, 71, &[vb, 33, idx as u32]);
    }

    let lbl_entry = b.id();
    let lbl_ret = b.id();
    let lbl_ok = b.id();
    let l1_hdr = b.id();
    let l1_body = b.id();
    let l1_cont = b.id();
    let l1_end = b.id();
    let l_red_then = b.id();
    let l_red_hdr = b.id();
    let l_red_body = b.id();
    let l_red_cont = b.id();
    let l_red_end = b.id();
    let l_red_merge = b.id();
    let l2_hdr = b.id();
    let l2_body = b.id();
    let l2_cont = b.id();
    let l2_end = b.id();

    let var_i = b.id();
    let var_ss = b.id();
    let var_k = b.id();

    SpvBuilder::push_inst(&mut b.code, 54, &[t_void, fn_main, 0, t_fn]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_entry]);
    SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_u32, var_i, 7]);
    SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_f32, var_ss, 7]);
    SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_u32, var_k, 7]);

    let p_lid = b.id();
    let lid = b.id();
    let p_h = b.id();
    let h = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_in_u32, p_lid, v_lid, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, lid, p_lid]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_in_u32, p_h, v_wgid, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, h, p_h]);

    let p_nh = b.id();
    let n_heads = b.id();
    let p_hd = b.id();
    let head_dim = b.id();
    let p_eps = b.id();
    let eps_u = b.id();
    let eps = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_nh, v_pc, c_i0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, n_heads, p_nh]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_hd, v_pc, c_i1]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, head_dim, p_hd]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_eps, v_pc, c_i2]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, eps_u, p_eps]);
    SpvBuilder::push_inst(&mut b.code, 124, &[t_f32, eps, eps_u]);
    let rs = if fused_res {
        let p_rs = b.id();
        let rs_u = b.id();
        let rsf = b.id();
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_rs, v_pc, c_i3]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, rs_u, p_rs]);
        SpvBuilder::push_inst(&mut b.code, 124, &[t_f32, rsf, rs_u]);
        rsf
    } else {
        0
    };

    // Uniform workgroup guard: if (h >= n_heads) return;
    let oob = b.id();
    SpvBuilder::push_inst(&mut b.code, 174, &[t_bool, oob, h, n_heads]);
    SpvBuilder::push_inst(&mut b.code, 247, &[lbl_ok, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[oob, lbl_ret, lbl_ok]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_ret]);
    SpvBuilder::push_inst(&mut b.code, 253, &[]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_ok]);
    let base = b.id();
    SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, base, h, head_dim]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_ss, c_f0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_i, lid]);
    SpvBuilder::push_inst(&mut b.code, 249, &[l1_hdr]);

    // Loop 1: parallel sum of squares (stride 64)
    SpvBuilder::push_inst(&mut b.code, 248, &[l1_hdr]);
    let i = b.id();
    let cmp1 = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, i, var_i]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp1, i, head_dim]);
    SpvBuilder::push_inst(&mut b.code, 246, &[l1_end, l1_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp1, l1_body, l1_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[l1_body]);
    let idx1 = b.id();
    let p_x1 = b.id();
    let x1 = b.id();
    let sq = b.id();
    let ss0 = b.id();
    let ss1 = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, idx1, base, i]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_x1, v_bufs[0], c_i0, idx1]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, x1, p_x1]);
    let xv = if fused_res {
        let p_pr = b.id();
        let pr = b.id();
        let spr = b.id();
        let sum_x = b.id();
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_pr, v_bufs[1], c_i0, idx1]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, pr, p_pr]);
        SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, spr, pr, rs]);
        SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, sum_x, x1, spr]);
        SpvBuilder::push_inst(&mut b.code, 62, &[p_x1, sum_x]);
        sum_x
    } else {
        x1
    };
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, sq, xv, xv]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, ss0, var_ss]);
    SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, ss1, ss0, sq]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_ss, ss1]);
    SpvBuilder::push_inst(&mut b.code, 249, &[l1_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[l1_cont]);
    let i_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, i_n, i, c_u64]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_i, i_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[l1_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[l1_end]);
    let ss_me = b.id();
    let p_sh_me = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, ss_me, var_ss]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_sh_me, v_sh, lid]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_sh_me, ss_me]);
    SpvBuilder::push_inst(&mut b.code, 224, &[c_u2, c_u2, c_sem]); // barrier 1

    // Thread 0 reduces sh[0..64] -> sh[0] = inv_rms
    let is_t0 = b.id();
    SpvBuilder::push_inst(&mut b.code, 170, &[t_bool, is_t0, lid, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 247, &[l_red_merge, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[is_t0, l_red_then, l_red_merge]);

    SpvBuilder::push_inst(&mut b.code, 248, &[l_red_then]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_ss, c_f0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_k, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[l_red_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[l_red_hdr]);
    let k = b.id();
    let cmp_k = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, k, var_k]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_k, k, c_u64]);
    SpvBuilder::push_inst(&mut b.code, 246, &[l_red_end, l_red_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_k, l_red_body, l_red_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[l_red_body]);
    let p_sk = b.id();
    let sk = b.id();
    let sr0 = b.id();
    let sr1 = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_sk, v_sh, k]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, sk, p_sk]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, sr0, var_ss]);
    SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, sr1, sr0, sk]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_ss, sr1]);
    SpvBuilder::push_inst(&mut b.code, 249, &[l_red_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[l_red_cont]);
    let k_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, k_n, k, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_k, k_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[l_red_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[l_red_end]);
    let ss_tot = b.id();
    let hd_f = b.id();
    let mean = b.id();
    let mean_eps = b.id();
    let inv0 = b.id();
    let p_sh0 = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, ss_tot, var_ss]);
    SpvBuilder::push_inst(&mut b.code, 112, &[t_f32, hd_f, head_dim]);
    SpvBuilder::push_inst(&mut b.code, 136, &[t_f32, mean, ss_tot, hd_f]);
    SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, mean_eps, mean, eps]);
    SpvBuilder::push_inst(&mut b.code, 12, &[t_f32, inv0, ext_glsl, 32, mean_eps]); // InverseSqrt
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_sh0, v_sh, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_sh0, inv0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[l_red_merge]);

    SpvBuilder::push_inst(&mut b.code, 248, &[l_red_merge]);
    SpvBuilder::push_inst(&mut b.code, 224, &[c_u2, c_u2, c_sem]); // barrier 2
    let p_sh0_r = b.id();
    let inv = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_sh0_r, v_sh, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, inv, p_sh0_r]);

    // Loop 2: parallel normalize & scale (stride 64)
    SpvBuilder::push_inst(&mut b.code, 62, &[var_i, lid]);
    SpvBuilder::push_inst(&mut b.code, 249, &[l2_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[l2_hdr]);
    let j = b.id();
    let cmp2 = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, j, var_i]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp2, j, head_dim]);
    SpvBuilder::push_inst(&mut b.code, 246, &[l2_end, l2_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp2, l2_body, l2_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[l2_body]);
    let idx2 = b.id();
    let p_x2 = b.id();
    let x2 = b.id();
    let p_w2 = b.id();
    let w2 = b.id();
    let t1 = b.id();
    let t2 = b.id();
    let p_d2 = b.id();
    let w_bind = if fused_res { v_bufs[2] } else { v_bufs[1] };
    let dst_bind = if fused_res { v_bufs[3] } else { v_bufs[2] };
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, idx2, base, j]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_x2, v_bufs[0], c_i0, idx2]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, x2, p_x2]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_w2, w_bind, c_i0, j]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, w2, p_w2]);
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, t1, x2, inv]);
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, t2, t1, w2]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_d2, dst_bind, c_i0, idx2]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_d2, t2]);
    SpvBuilder::push_inst(&mut b.code, 249, &[l2_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[l2_cont]);
    let j_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, j_n, j, c_u64]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_i, j_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[l2_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[l2_end]);
    SpvBuilder::push_inst(&mut b.code, 253, &[]);
    SpvBuilder::push_inst(&mut b.code, 56, &[]);
    b.finish()
}

/// Emit SPIR-V 1.0 scaled vector-add shader: `dst[dst_off + i] += src[i] * scale`.
/// Bindings: `0: dst`, `1: src`. Push constants: `pc0=n, pc1=scale_bits, pc2=dst_off`.
pub fn emit_vec_add_spirv() -> Vec<u32> {
    let mut s = SpvF32Shader::new(64);
    s.begin_main();
    let i = s.load_gid_x();
    let n = s.load_pc_u32(0);
    let scale = s.load_pc_f32(1);
    let dst_off = s.load_pc_u32(2);
    s.guard_oob_return(i, n);
    let di = s.op2(128, s.t_u32, dst_off, i);
    let d = s.load_buf(0, di);
    let x = s.load_buf(1, i);
    let sx = s.op2(133, s.t_f32, x, scale);
    let out = s.op2(129, s.t_f32, d, sx);
    s.store_buf(0, di, out);
    s.finish_main()
}

/// Emit SPIR-V 1.0 in-place RoPE shader (supports both NeoX split-half and interleaved layouts).
/// Bindings: `0: vec`, `1: inv_freqs`.
/// Push constants: `pc0=n_heads, pc1=head_dim, pc2=half, pc3=pos, pc4=neox_flag, pc5=base_off`.
pub fn emit_rope_spirv() -> Vec<u32> {
    let mut s = SpvF32Shader::new(64);
    let c_u1 = s.const_u32(1);
    let c_u2 = s.const_u32(2);
    s.begin_main();
    let idx = s.load_gid_x();
    let n_heads = s.load_pc_u32(0);
    let head_dim = s.load_pc_u32(1);
    let half = s.load_pc_u32(2);
    let pos = s.load_pc_u32(3);
    let neox = s.load_pc_u32(4);
    let base_off = s.load_pc_u32(5);
    let total = s.op2(132, s.t_u32, n_heads, half);
    s.guard_oob_return(idx, total);

    let h = s.op2(134, s.t_u32, idx, half); // OpUDiv
    let i = s.op2(137, s.t_u32, idx, half); // OpUMod
    let h_off = s.op2(132, s.t_u32, h, head_dim);
    let base = s.op2(128, s.t_u32, base_off, h_off);

    let is_neox = s.op2(171, s.t_bool, neox, s.c_u0); // OpINotEqual
    let i0_neox = s.op2(128, s.t_u32, base, i);
    let i1_neox = s.op2(128, s.t_u32, i0_neox, half);
    let two_i = s.op2(132, s.t_u32, i, c_u2);
    let i0_inter = s.op2(128, s.t_u32, base, two_i);
    let i1_inter = s.op2(128, s.t_u32, i0_inter, c_u1);

    let i0 = s.b.id();
    let i1 = s.b.id();
    SpvBuilder::push_inst(&mut s.b.code, 169, &[s.t_u32, i0, is_neox, i0_neox, i0_inter]); // OpSelect
    SpvBuilder::push_inst(&mut s.b.code, 169, &[s.t_u32, i1, is_neox, i1_neox, i1_inter]);

    let inv_f = s.load_buf(1, i);
    let pos_f = s.op1(112, s.t_f32, pos);
    let angle = s.op2(133, s.t_f32, pos_f, inv_f);
    let sn = s.glsl1(13, angle); // Sin
    let cs = s.glsl1(14, angle); // Cos

    let v0 = s.load_buf(0, i0);
    let v1 = s.load_buf(0, i1);
    let v0c = s.op2(133, s.t_f32, v0, cs);
    let v1s = s.op2(133, s.t_f32, v1, sn);
    let o0 = s.op2(131, s.t_f32, v0c, v1s);
    let v0s = s.op2(133, s.t_f32, v0, sn);
    let v1c = s.op2(133, s.t_f32, v1, cs);
    let o1 = s.op2(129, s.t_f32, v0s, v1c);
    s.store_buf(0, i0, o0);
    s.store_buf(0, i1, o1);
    s.finish_main()
}

/// Emit SPIR-V 1.0 KV-cache write shader: copies `k_in[src_off+i]`/`v_in[src_off+i]` into `k_cache`/`v_cache` at `dst_off+i`.
/// Bindings: `0: k_in`, `1: v_in`, `2: k_cache`, `3: v_cache`. Push constants: `pc0=kv_dim, pc1=dst_off, pc2=src_off`.
pub fn emit_kv_write_spirv() -> Vec<u32> {
    let mut s = SpvF32Shader::new(64);
    s.begin_main();
    let i = s.load_gid_x();
    let kv_dim = s.load_pc_u32(0);
    let dst_off = s.load_pc_u32(1);
    let src_off = s.load_pc_u32(2);
    s.guard_oob_return(i, kv_dim);
    let src = s.op2(128, s.t_u32, src_off, i);
    let dst = s.op2(128, s.t_u32, dst_off, i);
    let kv = s.load_buf(0, src);
    let vv = s.load_buf(1, src);
    s.store_buf(2, dst, kv);
    s.store_buf(3, dst, vv);
    s.finish_main()
}

/// Emit SPIR-V 1.0 64-thread Workgroup-SRAM Causal GQA FlashAttention shader (1 workgroup per head).
/// Keeps `q[0..head_dim]` and running `attn_out[0..head_dim]` strictly inside fast `Workgroup` SRAM
/// (zero global read-modify-writes inside the `t` loop!) with 64-lane coalesced `K`/`V` reads!
/// Bindings: `0: q`, `1: k_cache`, `2: v_cache`, `3: attn_out`.
/// Push constants: `pc0=n_heads, pc1=head_dim, pc2=kv_dim, pc3=kv_group, pc4=t_start, pc5=seq_len, pc6=attn_scale_bits, pc7=softcap_bits`.
/// Dispatch grid: `(n_heads, 1, 1)` (`LocalSize(64, 1, 1)`).
pub fn emit_gqa_attn_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    SpvBuilder::push_inst(&mut b.caps, 17, &[1]);
    let ext_glsl = b.id();
    let mut imp = vec![ext_glsl];
    imp.extend_from_slice(&SpvBuilder::str_words("GLSL.std.450"));
    SpvBuilder::push_inst(&mut b.ext_imports, 11, &imp);

    let t_void = b.id();
    let t_fn = b.id();
    let t_bool = b.id();
    let t_u32 = b.id();
    let t_i32 = b.id();
    let t_f32 = b.id();
    let t_v3u32 = b.id();
    let c_u64 = b.id();
    let c_u512 = b.id();
    let t_arr64 = b.id();
    let t_arr512 = b.id();
    let t_rt_f32 = b.id();
    let t_buf_f32 = b.id();
    let t_pc = b.id();

    let t_ptr_in_v3 = b.id();
    let t_ptr_in_u32 = b.id();
    let t_ptr_uni_buf = b.id();
    let t_ptr_uni_f32 = b.id();
    let t_ptr_wg_arr64 = b.id();
    let t_ptr_wg_arr512 = b.id();
    let t_ptr_wg_f32 = b.id();
    let t_ptr_pc = b.id();
    let t_ptr_pc_u32 = b.id();
    let t_ptr_fn_u32 = b.id();
    let t_ptr_fn_f32 = b.id();

    SpvBuilder::push_inst(&mut b.types_consts, 19, &[t_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 33, &[t_fn, t_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 20, &[t_bool]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[t_u32, 32, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[t_i32, 32, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 22, &[t_f32, 32]);
    SpvBuilder::push_inst(&mut b.types_consts, 23, &[t_v3u32, t_u32, 3]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u64, 64]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u512, 512]);
    SpvBuilder::push_inst(&mut b.types_consts, 28, &[t_arr64, t_f32, c_u64]);
    SpvBuilder::push_inst(&mut b.types_consts, 28, &[t_arr512, t_f32, c_u512]);
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_f32, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_f32, t_rt_f32]);
    let mut pc_fields = vec![t_pc];
    for _ in 0..VK_PC_WORDS {
        pc_fields.push(t_u32);
    }
    SpvBuilder::push_inst(&mut b.types_consts, 30, &pc_fields);

    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_v3, 1, t_v3u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_u32, 1, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf, 2, t_buf_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_f32, 2, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_wg_arr64, 4, t_arr64]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_wg_arr512, 4, t_arr512]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_wg_f32, 4, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc, 9, t_pc]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc_u32, 9, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_u32, 7, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_f32, 7, t_f32]);

    let c_u0 = b.id();
    let c_u1 = b.id();
    let c_u2 = b.id();
    let c_sem = b.id();
    let c_f0 = b.id();
    let c_f1 = b.id();
    let c_neg_big = b.id();
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u0, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u1, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u2, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_sem, 0x108]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_f0, 0.0f32.to_bits()]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_f1, 1.0f32.to_bits()]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_neg_big, (-1.0e20f32).to_bits()]);

    let mut pc_ci = Vec::with_capacity(9);
    for m in 0..9u32 {
        let id = b.id();
        SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, id, m]);
        pc_ci.push(id);
    }
    let c_i0 = pc_ci[0];

    let v_lid = b.id();
    let v_wgid = b.id();
    let v_bufs = [b.id(), b.id(), b.id(), b.id()];
    let v_pc = b.id();
    let v_sh_q = b.id();
    let v_sh_o = b.id();
    let v_sh_red = b.id();
    let fn_main = b.id();

    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_in_v3, v_lid, 1]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_in_v3, v_wgid, 1]);
    for &vb in &v_bufs {
        SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf, vb, 2]);
    }
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_pc, v_pc, 9]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_wg_arr512, v_sh_q, 4]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_wg_arr512, v_sh_o, 4]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_wg_arr64, v_sh_red, 4]);

    let mut ep = vec![5, fn_main];
    ep.extend_from_slice(&SpvBuilder::str_words("main"));
    ep.push(v_lid);
    ep.push(v_wgid);
    SpvBuilder::push_inst(&mut b.entries, 15, &ep);
    SpvBuilder::push_inst(&mut b.modes, 16, &[fn_main, 17, 64, 1, 1]);

    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_f32, 6, 4]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_f32, 3]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_f32, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_pc, 2]);
    for m in 0..(VK_PC_WORDS as u32) {
        SpvBuilder::push_inst(&mut b.decorations, 72, &[t_pc, m, 35, m * 4]);
    }
    SpvBuilder::push_inst(&mut b.decorations, 71, &[v_lid, 11, 27]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[v_wgid, 11, 26]);
    for (idx, &vb) in v_bufs.iter().enumerate() {
        SpvBuilder::push_inst(&mut b.decorations, 71, &[vb, 34, 0]);
        SpvBuilder::push_inst(&mut b.decorations, 71, &[vb, 33, idx as u32]);
    }

    let lbl_entry = b.id();
    let lbl_ret = b.id();
    let lbl_ok = b.id();
    let init_hdr = b.id();
    let init_body = b.id();
    let init_cont = b.id();
    let init_end = b.id();
    let t_hdr = b.id();
    let t_body = b.id();
    let t_cont = b.id();
    let t_end = b.id();
    let k_hdr = b.id();
    let k_body = b.id();
    let k_cont = b.id();
    let k_end = b.id();
    let s0_then = b.id();
    let s0_hdr = b.id();
    let s0_body = b.id();
    let s0_cont = b.id();
    let s0_end = b.id();
    let cap_then = b.id();
    let cap_merge = b.id();
    let s0_merge = b.id();
    let v_hdr = b.id();
    let v_body = b.id();
    let v_cont = b.id();
    let v_end = b.id();
    let inv_then = b.id();
    let inv_merge = b.id();
    let out_hdr = b.id();
    let out_body = b.id();
    let out_cont = b.id();
    let out_end = b.id();

    let var_d = b.id();
    let var_t = b.id();
    let var_k = b.id();
    let var_dot = b.id();
    let var_max = b.id();
    let var_sum = b.id();
    let var_score = b.id();

    SpvBuilder::push_inst(&mut b.code, 54, &[t_void, fn_main, 0, t_fn]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_entry]);
    for v in [var_d, var_t, var_k] {
        SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_u32, v, 7]);
    }
    for v in [var_dot, var_max, var_sum, var_score] {
        SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_f32, v, 7]);
    }

    let p_lid = b.id();
    let lid = b.id();
    let p_h = b.id();
    let h = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_in_u32, p_lid, v_lid, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, lid, p_lid]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_in_u32, p_h, v_wgid, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, h, p_h]);

    let mut load_pc = |idx: usize| -> u32 {
        let p = b.id();
        let v = b.id();
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p, v_pc, pc_ci[idx]]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, v, p]);
        v
    };
    let n_heads = load_pc(0);
    let head_dim = load_pc(1);
    let kv_dim = load_pc(2);
    let kv_group = load_pc(3);
    let t_start = load_pc(4);
    let seq_len = load_pc(5);
    let attn_scale_u = load_pc(6);
    let softcap_u = load_pc(7);
    let q_base_off = load_pc(8);
    let attn_scale = b.id();
    let softcap = b.id();
    SpvBuilder::push_inst(&mut b.code, 124, &[t_f32, attn_scale, attn_scale_u]);
    SpvBuilder::push_inst(&mut b.code, 124, &[t_f32, softcap, softcap_u]);

    // Uniform workgroup guard: if (h >= n_heads) return;
    let oob = b.id();
    SpvBuilder::push_inst(&mut b.code, 174, &[t_bool, oob, h, n_heads]);
    SpvBuilder::push_inst(&mut b.code, 247, &[lbl_ok, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[oob, lbl_ret, lbl_ok]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_ret]);
    SpvBuilder::push_inst(&mut b.code, 253, &[]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_ok]);
    let q_h_off = b.id();
    let q_off = b.id();
    let kv_h = b.id();
    let kv_h_off = b.id();
    SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, q_h_off, h, head_dim]);
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, q_off, q_base_off, q_h_off]);
    SpvBuilder::push_inst(&mut b.code, 134, &[t_u32, kv_h, h, kv_group]);
    SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, kv_h_off, kv_h, head_dim]);

    // Step 1: Load q[q_off + d] -> sh_q[d] and zero sh_o[d] in parallel (stride 64)
    SpvBuilder::push_inst(&mut b.code, 62, &[var_d, lid]);
    SpvBuilder::push_inst(&mut b.code, 249, &[init_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[init_hdr]);
    let d0 = b.id();
    let cmp_i = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, d0, var_d]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_i, d0, head_dim]);
    SpvBuilder::push_inst(&mut b.code, 246, &[init_end, init_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_i, init_body, init_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[init_body]);
    let qi0 = b.id();
    let p_q0 = b.id();
    let qv0 = b.id();
    let p_sq = b.id();
    let p_so = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, qi0, q_off, d0]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_q0, v_bufs[0], c_i0, qi0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, qv0, p_q0]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_sq, v_sh_q, d0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_sq, qv0]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_so, v_sh_o, d0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_so, c_f0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[init_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[init_cont]);
    let d0_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, d0_n, d0, c_u64]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_d, d0_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[init_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[init_end]);
    SpvBuilder::push_inst(&mut b.code, 224, &[c_u2, c_u2, c_sem]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_max, c_neg_big]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_sum, c_f0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_t, t_start]);
    SpvBuilder::push_inst(&mut b.code, 249, &[t_hdr]);

    // Step 2: Timestep loop t = t_start..seq_len (all 64 lanes execute in lockstep!)
    SpvBuilder::push_inst(&mut b.code, 248, &[t_hdr]);
    let t = b.id();
    let cmp_t = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, t, var_t]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_t, t, seq_len]);
    SpvBuilder::push_inst(&mut b.code, 246, &[t_end, t_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_t, t_body, t_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[t_body]);

    let t_kv = b.id();
    let kv_base = b.id();
    SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, t_kv, t, kv_dim]);
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, kv_base, t_kv, kv_h_off]);

    // Parallel dot product: 64 lanes read coalesced k_cache[kv_base + d] * sh_q[d]
    SpvBuilder::push_inst(&mut b.code, 62, &[var_dot, c_f0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_d, lid]);
    SpvBuilder::push_inst(&mut b.code, 249, &[k_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[k_hdr]);
    let dk = b.id();
    let cmp_k = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, dk, var_d]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_k, dk, head_dim]);
    SpvBuilder::push_inst(&mut b.code, 246, &[k_end, k_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_k, k_body, k_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[k_body]);
    let ki = b.id();
    let p_sqk = b.id();
    let qvk = b.id();
    let p_kv = b.id();
    let kv_val = b.id();
    let prod = b.id();
    let dot0 = b.id();
    let dot1 = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, ki, kv_base, dk]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_sqk, v_sh_q, dk]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, qvk, p_sqk]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_kv, v_bufs[1], c_i0, ki]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, kv_val, p_kv]);
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, prod, qvk, kv_val]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, dot0, var_dot]);
    SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, dot1, dot0, prod]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_dot, dot1]);
    SpvBuilder::push_inst(&mut b.code, 249, &[k_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[k_cont]);
    let dk_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, dk_n, dk, c_u64]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_d, dk_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[k_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[k_end]);
    let pdot = b.id();
    let p_rm = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, pdot, var_dot]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_rm, v_sh_red, lid]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_rm, pdot]);
    SpvBuilder::push_inst(&mut b.code, 224, &[c_u2, c_u2, c_sem]); // barrier: dot partials ready

    // Lane 0 reduces sh_red[0..64], updates online softmax, broadcasts alpha (sh_red[0]) & p (sh_red[1])
    let is_t0 = b.id();
    SpvBuilder::push_inst(&mut b.code, 170, &[t_bool, is_t0, lid, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 247, &[s0_merge, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[is_t0, s0_then, s0_merge]);

    SpvBuilder::push_inst(&mut b.code, 248, &[s0_then]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_dot, c_f0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_k, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[s0_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[s0_hdr]);
    let rk = b.id();
    let cmp_rk = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, rk, var_k]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_rk, rk, c_u64]);
    SpvBuilder::push_inst(&mut b.code, 246, &[s0_end, s0_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_rk, s0_body, s0_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[s0_body]);
    let p_rk = b.id();
    let rv = b.id();
    let rd0 = b.id();
    let rd1 = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_rk, v_sh_red, rk]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, rv, p_rk]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, rd0, var_dot]);
    SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, rd1, rd0, rv]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_dot, rd1]);
    SpvBuilder::push_inst(&mut b.code, 249, &[s0_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[s0_cont]);
    let rk_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, rk_n, rk, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_k, rk_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[s0_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[s0_end]);
    let dot_tot = b.id();
    let sc0 = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, dot_tot, var_dot]);
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, sc0, dot_tot, attn_scale]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_score, sc0]);

    let has_cap = b.id();
    SpvBuilder::push_inst(&mut b.code, 186, &[t_bool, has_cap, softcap, c_f0]);
    SpvBuilder::push_inst(&mut b.code, 247, &[cap_merge, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[has_cap, cap_then, cap_merge]);
    SpvBuilder::push_inst(&mut b.code, 248, &[cap_then]);
    let sc_div = b.id();
    let sc_th = b.id();
    let sc_cap = b.id();
    SpvBuilder::push_inst(&mut b.code, 136, &[t_f32, sc_div, sc0, softcap]);
    SpvBuilder::push_inst(&mut b.code, 12, &[t_f32, sc_th, ext_glsl, 21, sc_div]);
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, sc_cap, softcap, sc_th]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_score, sc_cap]);
    SpvBuilder::push_inst(&mut b.code, 249, &[cap_merge]);

    SpvBuilder::push_inst(&mut b.code, 248, &[cap_merge]);
    let score = b.id();
    let old_max = b.id();
    let new_max = b.id();
    let d_old = b.id();
    let d_cur = b.id();
    let alpha0 = b.id();
    let p_val0 = b.id();
    let old_sum = b.id();
    let sc_sum = b.id();
    let new_sum = b.id();
    let p_r0 = b.id();
    let p_r1 = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, score, var_score]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, old_max, var_max]);
    SpvBuilder::push_inst(&mut b.code, 12, &[t_f32, new_max, ext_glsl, 40, old_max, score]);
    SpvBuilder::push_inst(&mut b.code, 131, &[t_f32, d_old, old_max, new_max]);
    SpvBuilder::push_inst(&mut b.code, 131, &[t_f32, d_cur, score, new_max]);
    SpvBuilder::push_inst(&mut b.code, 12, &[t_f32, alpha0, ext_glsl, 27, d_old]);
    SpvBuilder::push_inst(&mut b.code, 12, &[t_f32, p_val0, ext_glsl, 27, d_cur]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, old_sum, var_sum]);
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, sc_sum, old_sum, alpha0]);
    SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, new_sum, sc_sum, p_val0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_max, new_max]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_sum, new_sum]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_r0, v_sh_red, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_r0, alpha0]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_r1, v_sh_red, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_r1, p_val0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[s0_merge]);

    SpvBuilder::push_inst(&mut b.code, 248, &[s0_merge]);
    SpvBuilder::push_inst(&mut b.code, 224, &[c_u2, c_u2, c_sem]); // barrier: alpha & p ready

    let p_ar = b.id();
    let alpha = b.id();
    let p_pr = b.id();
    let p_val = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_ar, v_sh_red, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, alpha, p_ar]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_pr, v_sh_red, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, p_val, p_pr]);

    // Parallel V accumulation into SRAM sh_o[d] (ZERO global writes inside loop!)
    SpvBuilder::push_inst(&mut b.code, 62, &[var_d, lid]);
    SpvBuilder::push_inst(&mut b.code, 249, &[v_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[v_hdr]);
    let dv = b.id();
    let cmp_v = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, dv, var_d]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_v, dv, head_dim]);
    SpvBuilder::push_inst(&mut b.code, 246, &[v_end, v_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_v, v_body, v_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[v_body]);
    let vi = b.id();
    let p_so_v = b.id();
    let o_old = b.id();
    let p_vv = b.id();
    let v_val = b.id();
    let o_sc = b.id();
    let pv = b.id();
    let o_new = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, vi, kv_base, dv]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_so_v, v_sh_o, dv]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, o_old, p_so_v]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_vv, v_bufs[2], c_i0, vi]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, v_val, p_vv]);
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, o_sc, o_old, alpha]);
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, pv, p_val, v_val]);
    SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, o_new, o_sc, pv]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_so_v, o_new]);
    SpvBuilder::push_inst(&mut b.code, 249, &[v_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[v_cont]);
    let dv_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, dv_n, dv, c_u64]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_d, dv_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[v_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[v_end]);
    SpvBuilder::push_inst(&mut b.code, 224, &[c_u2, c_u2, c_sem]); // barrier before next timestep overwrites sh_red
    SpvBuilder::push_inst(&mut b.code, 249, &[t_cont]);

    SpvBuilder::push_inst(&mut b.code, 248, &[t_cont]);
    let t_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, t_n, t, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_t, t_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[t_hdr]);

    // Step 3: Lane 0 broadcasts inv_sum = 1.0 / sum_exp
    SpvBuilder::push_inst(&mut b.code, 248, &[t_end]);
    SpvBuilder::push_inst(&mut b.code, 247, &[inv_merge, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[is_t0, inv_then, inv_merge]);
    SpvBuilder::push_inst(&mut b.code, 248, &[inv_then]);
    let sum_tot = b.id();
    let inv0 = b.id();
    let p_r0_inv = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, sum_tot, var_sum]);
    SpvBuilder::push_inst(&mut b.code, 136, &[t_f32, inv0, c_f1, sum_tot]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_r0_inv, v_sh_red, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_r0_inv, inv0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[inv_merge]);

    SpvBuilder::push_inst(&mut b.code, 248, &[inv_merge]);
    SpvBuilder::push_inst(&mut b.code, 224, &[c_u2, c_u2, c_sem]);
    let p_inv_r = b.id();
    let inv_sum = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_inv_r, v_sh_red, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, inv_sum, p_inv_r]);

    // Step 4: Coalesced parallel final write attn_out[q_off + d] = sh_o[d] * inv_sum
    SpvBuilder::push_inst(&mut b.code, 62, &[var_d, lid]);
    SpvBuilder::push_inst(&mut b.code, 249, &[out_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[out_hdr]);
    let dn = b.id();
    let cmp_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, dn, var_d]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_n, dn, head_dim]);
    SpvBuilder::push_inst(&mut b.code, 246, &[out_end, out_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_n, out_body, out_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[out_body]);
    let oi2 = b.id();
    let p_so_f = b.id();
    let ov = b.id();
    let on = b.id();
    let p_out = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, oi2, q_off, dn]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_so_f, v_sh_o, dn]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, ov, p_so_f]);
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, on, ov, inv_sum]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_out, v_bufs[3], c_i0, oi2]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_out, on]);
    SpvBuilder::push_inst(&mut b.code, 249, &[out_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[out_cont]);
    let dn_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, dn_n, dn, c_u64]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_d, dn_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[out_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[out_end]);
    SpvBuilder::push_inst(&mut b.code, 253, &[]);
    SpvBuilder::push_inst(&mut b.code, 56, &[]);
    b.finish()
}

/// Emit SPIR-V 1.0 FFN gated activation shader: `gate[i] = act(gate[i]) * up[i]`.
/// Bindings: `0: gate`, `1: up`. Push constants: `pc0=n, pc1=act_mode (0=SiLU, 1=ReLU2, 2=GeGLU)`.
pub fn emit_ffn_act_mul_spirv() -> Vec<u32> {
    let mut s = SpvF32Shader::new(64);
    let c_u1 = s.const_u32(1);
    let c_u2 = s.const_u32(2);
    let c_f0 = s.const_f32(0.0);
    let c_f1 = s.const_f32(1.0);
    let c_half = s.const_f32(0.5);
    let c_k1 = s.const_f32(0.7978845608);
    let c_k2 = s.const_f32(0.044715);
    s.begin_main();
    let var_act = s.fn_var_f32();
    let i = s.load_gid_x();
    let n = s.load_pc_u32(0);
    let mode = s.load_pc_u32(1);
    s.guard_oob_return(i, n);

    let g = s.load_buf(0, i);
    let u = s.load_buf(1, i);

    let is_relu2 = s.op2(170, s.t_bool, mode, c_u1); // OpIEqual
    let is_geglu = s.op2(170, s.t_bool, mode, c_u2);
    let lbl_relu2 = s.b.id();
    let lbl_not_r2 = s.b.id();
    let lbl_geglu = s.b.id();
    let lbl_silu = s.b.id();
    let lbl_merge_inner = s.b.id();
    let lbl_merge_outer = s.b.id();

    SpvBuilder::push_inst(&mut s.b.code, 247, &[lbl_merge_outer, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[is_relu2, lbl_relu2, lbl_not_r2]);

    s.label(lbl_relu2);
    let r = s.glsl2(40, g, c_f0);
    let r2 = s.op2(133, s.t_f32, r, r);
    s.store_var(var_act, r2);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[lbl_merge_outer]);

    s.label(lbl_not_r2);
    SpvBuilder::push_inst(&mut s.b.code, 247, &[lbl_merge_inner, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[is_geglu, lbl_geglu, lbl_silu]);

    s.label(lbl_geglu);
    let g2 = s.op2(133, s.t_f32, g, g);
    let k2g2 = s.op2(133, s.t_f32, c_k2, g2);
    let poly = s.op2(129, s.t_f32, c_f1, k2g2);
    let k1g = s.op2(133, s.t_f32, c_k1, g);
    let inner = s.op2(133, s.t_f32, k1g, poly);
    let th = s.glsl1(21, inner);
    let p1 = s.op2(129, s.t_f32, c_f1, th);
    let hg = s.op2(133, s.t_f32, c_half, g);
    let gelu = s.op2(133, s.t_f32, hg, p1);
    s.store_var(var_act, gelu);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[lbl_merge_inner]);

    s.label(lbl_silu);
    let neg_g = s.op1(127, s.t_f32, g); // OpFNegate
    let eg = s.glsl1(27, neg_g); // Exp
    let denom = s.op2(129, s.t_f32, c_f1, eg);
    let silu = s.op2(136, s.t_f32, g, denom);
    s.store_var(var_act, silu);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[lbl_merge_inner]);

    s.label(lbl_merge_inner);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[lbl_merge_outer]);

    s.label(lbl_merge_outer);
    let act = s.load_var_f32(var_act);
    let out = s.op2(133, s.t_f32, act, u);
    s.store_buf(0, i, out);
    s.finish_main()
}

/// Emit SPIR-V 1.0 slice-copy shader for single-submit batched Vulkan prefill:
/// `dst[i] = src[src_off + i]` (`i = gid.x < n`).
/// Bindings: `0: src`, `1: dst`. Push constants: `pc0=n, pc1=src_off`.
pub fn emit_copy_slice_spirv() -> Vec<u32> {
    let mut s = SpvF32Shader::new(64);
    s.begin_main();
    let i = s.load_gid_x();
    let n = s.load_pc_u32(0);
    let src_off = s.load_pc_u32(1);
    s.guard_oob_return(i, n);
    let si = s.op2(128, s.t_u32, src_off, i);
    let v = s.load_buf(0, si);
    s.store_buf(1, i, v);
    s.finish_main()
}

/// Emit SPIR-V 1.0 logit post-processing shader (optional `logit_scale` + `final_logit_softcap`).
/// Bindings: `0: logits`. Push constants: `pc0=n, pc1=inv_scale_bits, pc2=softcap_bits`.
pub fn emit_logit_post_spirv() -> Vec<u32> {
    let mut s = SpvF32Shader::new(64);
    let c_f0 = s.const_f32(0.0);
    s.begin_main();
    let var_v = s.fn_var_f32();
    let i = s.load_gid_x();
    let n = s.load_pc_u32(0);
    let inv_sc = s.load_pc_f32(1);
    let cap = s.load_pc_f32(2);
    s.guard_oob_return(i, n);

    let v0 = s.load_buf(0, i);
    let v1 = s.op2(133, s.t_f32, v0, inv_sc);
    s.store_var(var_v, v1);

    let has_cap = s.op2(186, s.t_bool, cap, c_f0);
    let l_then = s.b.id();
    let l_merge = s.b.id();
    SpvBuilder::push_inst(&mut s.b.code, 247, &[l_merge, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[has_cap, l_then, l_merge]);
    s.label(l_then);
    let d = s.op2(136, s.t_f32, v1, cap);
    let th = s.glsl1(21, d);
    let vc = s.op2(133, s.t_f32, cap, th);
    s.store_var(var_v, vc);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[l_merge]);
    s.label(l_merge);

    let vf = s.load_var_f32(var_v);
    s.store_buf(0, i, vf);
    s.finish_main()
}

/// Emit SPIR-V 1.0 Sparse MoE Router + Softmax + Top-k selector (1 workgroup of 64 threads, up to 256 experts).
/// Bindings: `0: x_in (f32[])`, `1: router (f32[])`, `2: top_idx (u32[])`, `3: top_w (f32[])`.
/// Push constants: `pc0=n_experts, pc1=d, pc2=top_k, pc3=norm_weights, pc4=weights_scale_bits`.
pub fn emit_moe_router_topk_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    SpvBuilder::push_inst(&mut b.caps, 17, &[1]);
    let ext_glsl = b.id();
    let mut imp = vec![ext_glsl];
    imp.extend_from_slice(&SpvBuilder::str_words("GLSL.std.450"));
    SpvBuilder::push_inst(&mut b.ext_imports, 11, &imp);

    let t_void = b.id();
    let t_fn = b.id();
    let t_bool = b.id();
    let t_u32 = b.id();
    let t_i32 = b.id();
    let t_f32 = b.id();
    let t_v3u32 = b.id();
    let c_u256 = b.id();
    let t_arr256 = b.id();
    let t_rt_f32 = b.id();
    let t_rt_u32 = b.id();
    let t_buf_f32 = b.id();
    let t_buf_u32 = b.id();
    let t_pc = b.id();

    let t_ptr_in_v3 = b.id();
    let t_ptr_in_u32 = b.id();
    let t_ptr_uni_buf_f32 = b.id();
    let t_ptr_uni_buf_u32 = b.id();
    let t_ptr_uni_f32 = b.id();
    let t_ptr_uni_u32 = b.id();
    let t_ptr_wg_arr = b.id();
    let t_ptr_wg_f32 = b.id();
    let t_ptr_pc = b.id();
    let t_ptr_pc_u32 = b.id();
    let t_ptr_fn_u32 = b.id();
    let t_ptr_fn_f32 = b.id();

    SpvBuilder::push_inst(&mut b.types_consts, 19, &[t_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 33, &[t_fn, t_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 20, &[t_bool]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[t_u32, 32, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[t_i32, 32, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 22, &[t_f32, 32]);
    SpvBuilder::push_inst(&mut b.types_consts, 23, &[t_v3u32, t_u32, 3]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u256, 256]);
    SpvBuilder::push_inst(&mut b.types_consts, 28, &[t_arr256, t_f32, c_u256]);
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_f32, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_u32, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_f32, t_rt_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_u32, t_rt_u32]);
    let mut pc_fields = vec![t_pc];
    for _ in 0..VK_PC_WORDS {
        pc_fields.push(t_u32);
    }
    SpvBuilder::push_inst(&mut b.types_consts, 30, &pc_fields);

    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_v3, 1, t_v3u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_u32, 1, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf_f32, 2, t_buf_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf_u32, 2, t_buf_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_f32, 2, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_u32, 2, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_wg_arr, 4, t_arr256]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_wg_f32, 4, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc, 9, t_pc]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc_u32, 9, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_u32, 7, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_f32, 7, t_f32]);

    let c_u0 = b.id();
    let c_u1 = b.id();
    let c_u2 = b.id();
    let c_u64 = b.id();
    let c_sem = b.id();
    let c_f0 = b.id();
    let c_f1 = b.id();
    let c_fneg1 = b.id();
    let c_fnegbig = b.id();
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u0, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u1, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u2, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u64, 64]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_sem, 0x108]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_f0, 0.0f32.to_bits()]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_f1, 1.0f32.to_bits()]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_fneg1, (-1.0f32).to_bits()]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_fnegbig, (-1.0e30f32).to_bits()]);

    let mut pc_ci = Vec::with_capacity(5);
    for m in 0..5u32 {
        let id = b.id();
        SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, id, m]);
        pc_ci.push(id);
    }
    let c_i0 = pc_ci[0];

    let v_lid = b.id();
    let v_x = b.id();
    let v_router = b.id();
    let v_top_idx = b.id();
    let v_top_w = b.id();
    let v_pc = b.id();
    let v_sh = b.id();
    let fn_main = b.id();

    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_in_v3, v_lid, 1]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_f32, v_x, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_f32, v_router, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_u32, v_top_idx, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_f32, v_top_w, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_pc, v_pc, 9]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_wg_arr, v_sh, 4]);

    let mut ep = vec![5, fn_main];
    ep.extend_from_slice(&SpvBuilder::str_words("main"));
    ep.push(v_lid);
    SpvBuilder::push_inst(&mut b.entries, 15, &ep);
    SpvBuilder::push_inst(&mut b.modes, 16, &[fn_main, 17, 64, 1, 1]);

    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_f32, 6, 4]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_u32, 6, 4]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_f32, 3]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_u32, 3]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_f32, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_u32, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_pc, 2]);
    for m in 0..(VK_PC_WORDS as u32) {
        SpvBuilder::push_inst(&mut b.decorations, 72, &[t_pc, m, 35, m * 4]);
    }
    SpvBuilder::push_inst(&mut b.decorations, 71, &[v_lid, 11, 27]);
    for (idx, vb) in [v_x, v_router, v_top_idx, v_top_w].iter().enumerate() {
        SpvBuilder::push_inst(&mut b.decorations, 71, &[*vb, 34, 0]);
        SpvBuilder::push_inst(&mut b.decorations, 71, &[*vb, 33, idx as u32]);
    }

    let lbl_entry = b.id();
    let le_hdr = b.id(); let le_body = b.id(); let le_cont = b.id(); let le_end = b.id();
    let ld_hdr = b.id(); let ld_body = b.id(); let ld_cont = b.id(); let ld_end = b.id();
    let t0_then = b.id(); let t0_merge = b.id();
    let lm_hdr = b.id(); let lm_body = b.id(); let lm_cont = b.id(); let lm_end = b.id();
    let lx_hdr = b.id(); let lx_body = b.id(); let lx_cont = b.id(); let lx_end = b.id();
    let lk_hdr = b.id(); let lk_body = b.id(); let lk_cont = b.id(); let lk_end = b.id();
    let la_hdr = b.id(); let la_body = b.id(); let la_then = b.id(); let la_merge = b.id(); let la_cont = b.id(); let la_end = b.id();
    let ln_then = b.id(); let ln_merge = b.id();
    let lf_hdr = b.id(); let lf_body = b.id(); let lf_cont = b.id(); let lf_end = b.id();

    let var_e = b.id();
    let var_i = b.id();
    let var_k = b.id();
    let var_best_e = b.id();
    let var_acc = b.id();
    let var_max = b.id();
    let var_sum = b.id();
    let var_best_v = b.id();
    let var_top_sum = b.id();
    let var_mult = b.id();

    SpvBuilder::push_inst(&mut b.code, 54, &[t_void, fn_main, 0, t_fn]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_entry]);
    for v in [var_e, var_i, var_k, var_best_e] {
        SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_u32, v, 7]);
    }
    for v in [var_acc, var_max, var_sum, var_best_v, var_top_sum, var_mult] {
        SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_f32, v, 7]);
    }

    let p_lid = b.id();
    let lid = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_in_u32, p_lid, v_lid, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, lid, p_lid]);

    let mut load_pc = |idx: usize| -> u32 {
        let p = b.id();
        let v = b.id();
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p, v_pc, pc_ci[idx]]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, v, p]);
        v
    };
    let n_exp = load_pc(0);
    let d_dim = load_pc(1);
    let top_k = load_pc(2);
    let norm_w = load_pc(3);
    let w_sc_u = load_pc(4);
    let w_sc = b.id();
    SpvBuilder::push_inst(&mut b.code, 124, &[t_f32, w_sc, w_sc_u]);

    // Step 1: Parallel router dot products (e = lid; e < n_exp; e += 64)
    SpvBuilder::push_inst(&mut b.code, 62, &[var_e, lid]);
    SpvBuilder::push_inst(&mut b.code, 249, &[le_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[le_hdr]);
    let e = b.id();
    let cmp_e = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, e, var_e]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_e, e, n_exp]);
    SpvBuilder::push_inst(&mut b.code, 246, &[le_end, le_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_e, le_body, le_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[le_body]);
    let r_base = b.id();
    SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, r_base, e, d_dim]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_acc, c_f0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_i, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[ld_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[ld_hdr]);
    let i = b.id();
    let cmp_i = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, i, var_i]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_i, i, d_dim]);
    SpvBuilder::push_inst(&mut b.code, 246, &[ld_end, ld_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_i, ld_body, ld_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[ld_body]);
    let ri = b.id();
    let pr = b.id(); let rv = b.id();
    let px = b.id(); let xv = b.id();
    let prod = b.id(); let a0 = b.id(); let a1 = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, ri, r_base, i]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, pr, v_router, c_i0, ri]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, rv, pr]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, px, v_x, c_i0, i]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, xv, px]);
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, prod, rv, xv]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, a0, var_acc]);
    SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, a1, a0, prod]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_acc, a1]);
    SpvBuilder::push_inst(&mut b.code, 249, &[ld_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[ld_cont]);
    let i_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, i_n, i, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_i, i_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[ld_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[ld_end]);
    let logit = b.id(); let p_sh_e = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, logit, var_acc]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_sh_e, v_sh, e]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_sh_e, logit]);
    SpvBuilder::push_inst(&mut b.code, 249, &[le_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[le_cont]);
    let e_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, e_n, e, c_u64]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_e, e_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[le_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[le_end]);
    SpvBuilder::push_inst(&mut b.code, 224, &[c_u2, c_u2, c_sem]); // barrier

    // Step 2: Thread 0 computes Softmax + Top-k selection + optional renormalization
    let is_t0 = b.id();
    SpvBuilder::push_inst(&mut b.code, 170, &[t_bool, is_t0, lid, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 247, &[t0_merge, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[is_t0, t0_then, t0_merge]);
    SpvBuilder::push_inst(&mut b.code, 248, &[t0_then]);

    // 2a. max_l across 0..n_exp
    SpvBuilder::push_inst(&mut b.code, 62, &[var_max, c_fnegbig]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_e, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lm_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lm_hdr]);
    let em = b.id(); let cmp_em = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, em, var_e]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_em, em, n_exp]);
    SpvBuilder::push_inst(&mut b.code, 246, &[lm_end, lm_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_em, lm_body, lm_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lm_body]);
    let pm = b.id(); let vm = b.id(); let m0 = b.id(); let m1 = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, pm, v_sh, em]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, vm, pm]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, m0, var_max]);
    SpvBuilder::push_inst(&mut b.code, 12, &[t_f32, m1, ext_glsl, 40, m0, vm]); // FMax
    SpvBuilder::push_inst(&mut b.code, 62, &[var_max, m1]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lm_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lm_cont]);
    let em_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, em_n, em, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_e, em_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lm_hdr]);

    // 2b. sh[e] = exp(sh[e] - max_l), sum += sh[e]
    SpvBuilder::push_inst(&mut b.code, 248, &[lm_end]);
    let max_l = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, max_l, var_max]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_sum, c_f0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_e, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lx_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lx_hdr]);
    let ex = b.id(); let cmp_ex = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, ex, var_e]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_ex, ex, n_exp]);
    SpvBuilder::push_inst(&mut b.code, 246, &[lx_end, lx_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_ex, lx_body, lx_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lx_body]);
    let px2 = b.id(); let vx = b.id(); let dx = b.id(); let ev = b.id(); let s0 = b.id(); let s1 = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, px2, v_sh, ex]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, vx, px2]);
    SpvBuilder::push_inst(&mut b.code, 131, &[t_f32, dx, vx, max_l]);
    SpvBuilder::push_inst(&mut b.code, 12, &[t_f32, ev, ext_glsl, 27, dx]); // Exp
    SpvBuilder::push_inst(&mut b.code, 62, &[px2, ev]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, s0, var_sum]);
    SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, s1, s0, ev]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_sum, s1]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lx_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lx_cont]);
    let ex_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, ex_n, ex, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_e, ex_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lx_hdr]);

    // 2c. Select top_k experts iteratively
    SpvBuilder::push_inst(&mut b.code, 248, &[lx_end]);
    let sum_exp = b.id(); let inv_sum = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, sum_exp, var_sum]);
    SpvBuilder::push_inst(&mut b.code, 136, &[t_f32, inv_sum, c_f1, sum_exp]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_top_sum, c_f0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_k, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lk_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lk_hdr]);
    let k = b.id(); let cmp_k = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, k, var_k]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_k, k, top_k]);
    SpvBuilder::push_inst(&mut b.code, 246, &[lk_end, lk_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_k, lk_body, lk_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lk_body]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_best_v, c_fneg1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_best_e, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_e, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[la_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[la_hdr]);
    let ea = b.id(); let cmp_ea = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, ea, var_e]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_ea, ea, n_exp]);
    SpvBuilder::push_inst(&mut b.code, 246, &[la_end, la_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_ea, la_body, la_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[la_body]);
    let pa = b.id(); let va = b.id(); let bv = b.id(); let gt = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, pa, v_sh, ea]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, va, pa]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, bv, var_best_v]);
    SpvBuilder::push_inst(&mut b.code, 186, &[t_bool, gt, va, bv]); // OpFOrdGreaterThan
    SpvBuilder::push_inst(&mut b.code, 247, &[la_merge, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[gt, la_then, la_merge]);
    SpvBuilder::push_inst(&mut b.code, 248, &[la_then]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_best_v, va]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_best_e, ea]);
    SpvBuilder::push_inst(&mut b.code, 249, &[la_merge]);
    SpvBuilder::push_inst(&mut b.code, 248, &[la_merge]);
    SpvBuilder::push_inst(&mut b.code, 249, &[la_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[la_cont]);
    let ea_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, ea_n, ea, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_e, ea_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[la_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[la_end]);
    let be = b.id(); let bval = b.id(); let prob = b.id();
    let p_mark = b.id(); let p_ti = b.id(); let p_tw = b.id();
    let ts0 = b.id(); let ts1 = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, be, var_best_e]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, bval, var_best_v]);
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, prob, bval, inv_sum]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_mark, v_sh, be]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_mark, c_fneg1]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_u32, p_ti, v_top_idx, c_i0, k]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_ti, be]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_tw, v_top_w, c_i0, k]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_tw, prob]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, ts0, var_top_sum]);
    SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, ts1, ts0, prob]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_top_sum, ts1]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lk_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lk_cont]);
    let k_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, k_n, k, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_k, k_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lk_hdr]);

    // 2d. Apply optional norm_weights + weights_scale to top_w[0..top_k]
    SpvBuilder::push_inst(&mut b.code, 248, &[lk_end]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_mult, w_sc]);
    let do_norm = b.id();
    SpvBuilder::push_inst(&mut b.code, 171, &[t_bool, do_norm, norm_w, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 247, &[ln_merge, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[do_norm, ln_then, ln_merge]);
    SpvBuilder::push_inst(&mut b.code, 248, &[ln_then]);
    let tsum = b.id(); let mult_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, tsum, var_top_sum]);
    SpvBuilder::push_inst(&mut b.code, 136, &[t_f32, mult_n, w_sc, tsum]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_mult, mult_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[ln_merge]);
    SpvBuilder::push_inst(&mut b.code, 248, &[ln_merge]);
    let final_mult = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, final_mult, var_mult]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_k, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lf_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lf_hdr]);
    let kf = b.id(); let cmp_kf = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, kf, var_k]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_kf, kf, top_k]);
    SpvBuilder::push_inst(&mut b.code, 246, &[lf_end, lf_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_kf, lf_body, lf_end]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lf_body]);
    let p_w = b.id(); let w0 = b.id(); let w1 = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_w, v_top_w, c_i0, kf]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, w0, p_w]);
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, w1, w0, final_mult]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_w, w1]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lf_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lf_cont]);
    let kf_n = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, kf_n, kf, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_k, kf_n]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lf_hdr]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lf_end]);
    SpvBuilder::push_inst(&mut b.code, 249, &[t0_merge]);

    SpvBuilder::push_inst(&mut b.code, 248, &[t0_merge]);
    SpvBuilder::push_inst(&mut b.code, 253, &[]);
    SpvBuilder::push_inst(&mut b.code, 56, &[]);
    b.finish()
}

/// Emit SPIR-V 1.0 MoE weighted gated FFN activation:
/// `moe_gate[i] = top_w[i / stride] * act(moe_gate[i]) * moe_up[i]`.
/// Bindings: `0: moe_gate`, `1: moe_up`, `2: top_w`.
/// Push constants: `pc0=total (top_k * stride), pc1=act_mode, pc2=stride (d_ff_exp_pad), pc3=d_ff_exp`.
pub fn emit_moe_act_mul_spirv() -> Vec<u32> {
    let mut s = SpvF32Shader::new(64);
    let c_u1 = s.const_u32(1);
    let c_u2 = s.const_u32(2);
    let c_f0 = s.const_f32(0.0);
    let c_f1 = s.const_f32(1.0);
    let c_half = s.const_f32(0.5);
    let c_k1 = s.const_f32(0.7978845608);
    let c_k2 = s.const_f32(0.044715);
    s.begin_main();
    let var_act = s.fn_var_f32();
    let i = s.load_gid_x();
    let total = s.load_pc_u32(0);
    let mode = s.load_pc_u32(1);
    let stride = s.load_pc_u32(2);
    let d_ff_exp = s.load_pc_u32(3);
    s.guard_oob_return(i, total);

    let slot = s.op2(134, s.t_u32, i, stride);
    let col = s.op2(137, s.t_u32, i, stride);
    let is_pad = s.op2(174, s.t_bool, col, d_ff_exp);
    let lbl_pad = s.b.id();
    let lbl_run = s.b.id();
    SpvBuilder::push_inst(&mut s.b.code, 247, &[lbl_run, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[is_pad, lbl_pad, lbl_run]);
    s.label(lbl_pad);
    s.store_buf(0, i, c_f0);
    SpvBuilder::push_inst(&mut s.b.code, 253, &[]);

    s.label(lbl_run);
    let g = s.load_buf(0, i);
    let u = s.load_buf(1, i);
    let w_e = s.load_buf(2, slot);

    let is_relu2 = s.op2(170, s.t_bool, mode, c_u1);
    let is_geglu = s.op2(170, s.t_bool, mode, c_u2);
    let lbl_relu2 = s.b.id();
    let lbl_not_r2 = s.b.id();
    let lbl_geglu = s.b.id();
    let lbl_silu = s.b.id();
    let lbl_merge_inner = s.b.id();
    let lbl_merge_outer = s.b.id();

    SpvBuilder::push_inst(&mut s.b.code, 247, &[lbl_merge_outer, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[is_relu2, lbl_relu2, lbl_not_r2]);
    s.label(lbl_relu2);
    let r = s.glsl2(40, g, c_f0);
    let r2 = s.op2(133, s.t_f32, r, r);
    s.store_var(var_act, r2);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[lbl_merge_outer]);

    s.label(lbl_not_r2);
    SpvBuilder::push_inst(&mut s.b.code, 247, &[lbl_merge_inner, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[is_geglu, lbl_geglu, lbl_silu]);
    s.label(lbl_geglu);
    let g2 = s.op2(133, s.t_f32, g, g);
    let k2g2 = s.op2(133, s.t_f32, c_k2, g2);
    let poly = s.op2(129, s.t_f32, c_f1, k2g2);
    let k1g = s.op2(133, s.t_f32, c_k1, g);
    let inner = s.op2(133, s.t_f32, k1g, poly);
    let th = s.glsl1(21, inner);
    let p1 = s.op2(129, s.t_f32, c_f1, th);
    let hg = s.op2(133, s.t_f32, c_half, g);
    let gelu = s.op2(133, s.t_f32, hg, p1);
    s.store_var(var_act, gelu);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[lbl_merge_inner]);

    s.label(lbl_silu);
    let neg_g = s.op1(127, s.t_f32, g);
    let eg = s.glsl1(27, neg_g);
    let denom = s.op2(129, s.t_f32, c_f1, eg);
    let silu = s.op2(136, s.t_f32, g, denom);
    s.store_var(var_act, silu);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[lbl_merge_inner]);

    s.label(lbl_merge_inner);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[lbl_merge_outer]);

    s.label(lbl_merge_outer);
    let act = s.load_var_f32(var_act);
    let gu = s.op2(133, s.t_f32, act, u);
    let out = s.op2(133, s.t_f32, gu, w_e);
    s.store_buf(0, i, out);
    s.finish_main()
}

/// Emit SPIR-V 1.0 packed-VRAM Sparse MoE cooperative `4×16` matvec (`Q4_32` or `Q8_32`):
/// - `is_down_accum == false` (`gate_all`/`up_all`): dispatched `(rows.div_ceil(4), top_k, 1)`,
///   reads `exp = top_idx[wg_id.y]`, writes `out_y[wg_id.y * y_stride + r]`.
/// - `is_down_accum == true` (`down_all`): dispatched `(rows.div_ceil(4), 1, 1)`,
///   loops `slot = 0..top_k`, accumulates `down_exps[top_idx[slot]] * x[slot * x_stride..]` into `out_y[r]`.
/// Bindings: `0: qs (v4u32[])`, `1: scales (f32[])`, `2: x_in (v4f32[])`, `3: out_y (f32[])`, `4: top_idx (u32[])`.
/// Push constants: `pc0=rows, pc1=cols_pad, pc2=bpr, pc3=y_stride_or_topk`.
pub fn emit_moe_matvec_spirv(is_q4: bool, is_down_accum: bool) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    SpvBuilder::push_inst(&mut b.caps, 17, &[1]);

    let t_void = b.id();
    let t_fn = b.id();
    let t_bool = b.id();
    let t_u32 = b.id();
    let t_i32 = b.id();
    let t_f32 = b.id();
    let t_v3u32 = b.id();
    let t_v4u32 = b.id();
    let t_v4f32 = b.id();
    let c_sh_len = b.id();
    let t_arr_sh = b.id();
    let t_rt_qs = b.id();
    let t_rt_f32 = b.id();
    let t_rt_u32 = b.id();
    let t_rt_v4f32 = b.id();
    let t_buf_qs = b.id();
    let t_buf_f32 = b.id();
    let t_buf_u32 = b.id();
    let t_buf_v4f32 = b.id();
    let t_pc = b.id();

    let t_ptr_in_v3 = b.id();
    let t_ptr_in_u32 = b.id();
    let t_ptr_uni_buf_qs = b.id();
    let t_ptr_uni_buf_f32 = b.id();
    let t_ptr_uni_buf_u32 = b.id();
    let t_ptr_uni_buf_v4f32 = b.id();
    let t_ptr_uni_qs = b.id();
    let t_ptr_uni_f32 = b.id();
    let t_ptr_uni_u32 = b.id();
    let t_ptr_uni_v4f32 = b.id();
    let t_ptr_wg_arr = b.id();
    let t_ptr_wg_f32 = b.id();
    let t_ptr_pc = b.id();
    let t_ptr_pc_u32 = b.id();
    let t_ptr_fn_u32 = b.id();
    let t_ptr_fn_f32 = b.id();

    SpvBuilder::push_inst(&mut b.types_consts, 19, &[t_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 33, &[t_fn, t_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 20, &[t_bool]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[t_u32, 32, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[t_i32, 32, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 22, &[t_f32, 32]);
    SpvBuilder::push_inst(&mut b.types_consts, 23, &[t_v3u32, t_u32, 3]);
    SpvBuilder::push_inst(&mut b.types_consts, 23, &[t_v4u32, t_u32, 4]);
    SpvBuilder::push_inst(&mut b.types_consts, 23, &[t_v4f32, t_f32, 4]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_sh_len, 64]);
    SpvBuilder::push_inst(&mut b.types_consts, 28, &[t_arr_sh, t_f32, c_sh_len]);
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_qs, t_v4u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_f32, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_u32, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_v4f32, t_v4f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_qs, t_rt_qs]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_f32, t_rt_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_u32, t_rt_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_v4f32, t_rt_v4f32]);
    let mut pc_fields = vec![t_pc];
    for _ in 0..VK_PC_WORDS {
        pc_fields.push(t_u32);
    }
    SpvBuilder::push_inst(&mut b.types_consts, 30, &pc_fields);

    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_v3, 1, t_v3u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_u32, 1, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf_qs, 2, t_buf_qs]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf_f32, 2, t_buf_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf_u32, 2, t_buf_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf_v4f32, 2, t_buf_v4f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_qs, 2, t_v4u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_f32, 2, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_u32, 2, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_v4f32, 2, t_v4f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_wg_arr, 4, t_arr_sh]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_wg_f32, 4, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc, 9, t_pc]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc_u32, 9, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_u32, 7, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_f32, 7, t_f32]);

    let c_u0 = b.id(); let c_u1 = b.id(); let c_u2 = b.id(); let c_u3 = b.id();
    let c_u4 = b.id(); let c_u8 = b.id(); let c_u15 = b.id(); let c_u16 = b.id();
    let c_sem = b.id();
    let c_i0 = b.id(); let c_i1 = b.id(); let c_i2 = b.id(); let c_i3 = b.id();
    let c_f0 = b.id(); let c_f8 = b.id();
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u0, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u1, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u2, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u3, 3]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u4, 4]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u8, 8]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u15, 15]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u16, 16]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_sem, 0x108]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i0, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i1, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i2, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i3, 3]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_f0, 0.0f32.to_bits()]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_f8, 8.0f32.to_bits()]);

    let elems_per_word = if is_q4 { 8u32 } else { 4u32 };
    let bit_width = if is_q4 { 4u32 } else { 8u32 };
    let mut bit_offs = Vec::new();
    for k in 0..elems_per_word {
        let bo = b.id();
        SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, bo, k * bit_width]);
        bit_offs.push(bo);
    }
    let mut u_consts = Vec::with_capacity(16);
    for l in 0..16u32 {
        let lc = b.id();
        SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, lc, l]);
        u_consts.push(lc);
    }

    let v_lid = b.id(); let v_wgid = b.id();
    let v_qs = b.id(); let v_scales = b.id(); let v_x = b.id(); let v_y = b.id(); let v_top_idx = b.id();
    let v_pc = b.id(); let v_sh = b.id();
    let fn_main = b.id();

    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_in_v3, v_lid, 1]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_in_v3, v_wgid, 1]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_qs, v_qs, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_f32, v_scales, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_v4f32, v_x, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_f32, v_y, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_u32, v_top_idx, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_pc, v_pc, 9]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_wg_arr, v_sh, 4]);

    let mut ep = vec![5, fn_main];
    ep.extend_from_slice(&SpvBuilder::str_words("main"));
    ep.push(v_lid);
    ep.push(v_wgid);
    SpvBuilder::push_inst(&mut b.entries, 15, &ep);
    SpvBuilder::push_inst(&mut b.modes, 16, &[fn_main, 17, 64, 1, 1]);

    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_qs, 6, 16]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_f32, 6, 4]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_u32, 6, 4]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_v4f32, 6, 16]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_qs, 3]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_f32, 3]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_u32, 3]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_v4f32, 3]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_qs, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_f32, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_u32, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_v4f32, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_pc, 2]);
    for m in 0..(VK_PC_WORDS as u32) {
        SpvBuilder::push_inst(&mut b.decorations, 72, &[t_pc, m, 35, m * 4]);
    }
    SpvBuilder::push_inst(&mut b.decorations, 71, &[v_lid, 11, 27]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[v_wgid, 11, 26]);
    for (idx, var) in [v_qs, v_scales, v_x, v_y, v_top_idx].iter().enumerate() {
        SpvBuilder::push_inst(&mut b.decorations, 71, &[*var, 34, 0]);
        SpvBuilder::push_inst(&mut b.decorations, 71, &[*var, 33, idx as u32]);
    }

    let lbl_entry = b.id();
    let lbl_in_bounds = b.id();
    let lbl_after_work = b.id();
    let lbl_slot_hdr = b.id();
    let lbl_slot_body = b.id();
    let lbl_slot_cont = b.id();
    let lbl_slot_end = b.id();
    let lbl_blk_hdr = b.id();
    let lbl_blk_body = b.id();
    let lbl_blk_cont = b.id();
    let lbl_blk_end = b.id();
    let lbl_write_out = b.id();
    let lbl_done = b.id();

    let var_acc = b.id();
    let var_blk = b.id();
    let var_slot = b.id();

    SpvBuilder::push_inst(&mut b.code, 54, &[t_void, fn_main, 0, t_fn]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_entry]);
    SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_f32, var_acc, 7]);
    SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_u32, var_blk, 7]);
    SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_u32, var_slot, 7]);

    let p_lid = b.id(); let lid = b.id();
    let p_wgx = b.id(); let wgx = b.id();
    let p_wgy = b.id(); let wgy = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_in_u32, p_lid, v_lid, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, lid, p_lid]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_in_u32, p_wgx, v_wgid, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, wgx, p_wgx]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_in_u32, p_wgy, v_wgid, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, wgy, p_wgy]);

    let row_local = b.id(); let lane = b.id(); let wg_rbase = b.id(); let r = b.id();
    SpvBuilder::push_inst(&mut b.code, 194, &[t_u32, row_local, lid, c_u4]);
    SpvBuilder::push_inst(&mut b.code, 199, &[t_u32, lane, lid, c_u15]);
    SpvBuilder::push_inst(&mut b.code, 196, &[t_u32, wg_rbase, wgx, c_u2]);
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, r, wg_rbase, row_local]);

    let p_rows = b.id(); let rows = b.id();
    let p_cp = b.id(); let cols_pad = b.id();
    let p_bpr = b.id(); let bpr = b.id();
    let p_pc3 = b.id(); let pc3 = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_rows, v_pc, c_i0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, rows, p_rows]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_cp, v_pc, c_i1]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, cols_pad, p_cp]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_bpr, v_pc, c_i2]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, bpr, p_bpr]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_pc3, v_pc, c_i3]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, pc3, p_pc3]);

    let exp_blks = b.id();
    let x_v4_stride = b.id();
    SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, exp_blks, rows, bpr]);
    SpvBuilder::push_inst(&mut b.code, 194, &[t_u32, x_v4_stride, cols_pad, c_u2]);

    SpvBuilder::push_inst(&mut b.code, 62, &[var_acc, c_f0]);
    let r_valid = b.id();
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, r_valid, r, rows]);
    SpvBuilder::push_inst(&mut b.code, 247, &[lbl_after_work, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[r_valid, lbl_in_bounds, lbl_after_work]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_in_bounds]);
    let slot_start = if is_down_accum { c_u0 } else { wgy };
    let slot_end = if is_down_accum {
        pc3
    } else {
        let s1 = b.id();
        SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, s1, wgy, c_u1]);
        s1
    };
    SpvBuilder::push_inst(&mut b.code, 62, &[var_slot, slot_start]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_slot_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_slot_hdr]);
    let slot = b.id(); let cmp_slot = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, slot, var_slot]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_slot, slot, slot_end]);
    SpvBuilder::push_inst(&mut b.code, 246, &[lbl_slot_end, lbl_slot_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_slot, lbl_slot_body, lbl_slot_end]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_slot_body]);
    let p_eidx = b.id(); let exp_idx = b.id();
    let exp_base = b.id(); let r_blks = b.id(); let row_blk_base = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_u32, p_eidx, v_top_idx, c_i0, slot]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, exp_idx, p_eidx]);
    SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, exp_base, exp_idx, exp_blks]);
    SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, r_blks, r, bpr]);
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, row_blk_base, exp_base, r_blks]);

    let x_slot_v4 = if is_down_accum {
        let xs = b.id();
        SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, xs, slot, x_v4_stride]);
        xs
    } else {
        c_u0
    };

    SpvBuilder::push_inst(&mut b.code, 62, &[var_blk, lane]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_blk_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_blk_hdr]);
    let blk = b.id(); let cmp_blk = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, blk, var_blk]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_blk, blk, bpr]);
    SpvBuilder::push_inst(&mut b.code, 246, &[lbl_blk_end, lbl_blk_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_blk, lbl_blk_body, lbl_blk_end]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_blk_body]);
    let blk_idx = b.id(); let p_sc = b.id(); let sc = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, blk_idx, row_blk_base, blk]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_sc, v_scales, c_i0, blk_idx]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, sc, p_sc]);

    let x4_blk = b.id(); let x4_base = b.id();
    SpvBuilder::push_inst(&mut b.code, 196, &[t_u32, x4_blk, blk, c_u3]);
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, x4_base, x_slot_v4, x4_blk]);
    let mut x_vecs = Vec::with_capacity(8);
    for q in 0..8usize {
        let xi = b.id(); let px = b.id(); let xv = b.id();
        SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, xi, x4_base, u_consts[q]]);
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_v4f32, px, v_x, c_i0, xi]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_v4f32, xv, px]);
        x_vecs.push(xv);
    }

    let mut words = Vec::new();
    if is_q4 {
        let pq = b.id(); let qv = b.id();
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_qs, pq, v_qs, c_i0, blk_idx]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_v4u32, qv, pq]);
        for c in 0..4u32 {
            let w = b.id();
            SpvBuilder::push_inst(&mut b.code, 81, &[t_u32, w, qv, c]);
            words.push(w);
        }
    } else {
        let qbase = b.id();
        SpvBuilder::push_inst(&mut b.code, 196, &[t_u32, qbase, blk_idx, c_u1]);
        for half_q in 0..2usize {
            let qi = b.id(); let pq = b.id(); let qv = b.id();
            SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, qi, qbase, u_consts[half_q]]);
            SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_qs, pq, v_qs, c_i0, qi]);
            SpvBuilder::push_inst(&mut b.code, 61, &[t_v4u32, qv, pq]);
            for c in 0..4u32 {
                let w = b.id();
                SpvBuilder::push_inst(&mut b.code, 81, &[t_u32, w, qv, c]);
                words.push(w);
            }
        }
    }

    let width_c = if is_q4 { c_u4 } else { c_u8 };
    let mut bsum = c_f0;
    for q in 0..8usize {
        let mut w_lanes = [0u32; 4];
        for lane4 in 0..4usize {
            let elem = q * 4 + lane4;
            let wi = elem / (elems_per_word as usize);
            let k = elem % (elems_per_word as usize);
            let word = words[wi];
            w_lanes[lane4] = if is_q4 {
                let nib = b.id(); let nf = b.id(); let wf = b.id();
                SpvBuilder::push_inst(&mut b.code, 203, &[t_u32, nib, word, bit_offs[k], width_c]);
                SpvBuilder::push_inst(&mut b.code, 112, &[t_f32, nf, nib]);
                SpvBuilder::push_inst(&mut b.code, 131, &[t_f32, wf, nf, c_f8]);
                wf
            } else {
                let wi32 = b.id(); let s8 = b.id(); let wf = b.id();
                SpvBuilder::push_inst(&mut b.code, 124, &[t_i32, wi32, word]);
                SpvBuilder::push_inst(&mut b.code, 202, &[t_i32, s8, wi32, bit_offs[k], width_c]);
                SpvBuilder::push_inst(&mut b.code, 111, &[t_f32, wf, s8]);
                wf
            };
        }
        let wv4 = b.id(); let dp = b.id();
        SpvBuilder::push_inst(&mut b.code, 80, &[t_v4f32, wv4, w_lanes[0], w_lanes[1], w_lanes[2], w_lanes[3]]);
        SpvBuilder::push_inst(&mut b.code, 148, &[t_f32, dp, wv4, x_vecs[q]]);
        if q == 0 {
            bsum = dp;
        } else {
            let ns = b.id();
            SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, ns, bsum, dp]);
            bsum = ns;
        }
    }

    let scaled = b.id(); let acc_old = b.id(); let acc_new = b.id();
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, scaled, bsum, sc]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, acc_old, var_acc]);
    SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, acc_new, acc_old, scaled]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_acc, acc_new]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_blk_cont]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_blk_cont]);
    let blk_next = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, blk_next, blk, c_u16]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_blk, blk_next]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_blk_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_blk_end]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_slot_cont]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_slot_cont]);
    let slot_next = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, slot_next, slot, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_slot, slot_next]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_slot_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_slot_end]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_after_work]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_after_work]);
    let acc_part = b.id(); let p_sh_me = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, acc_part, var_acc]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_sh_me, v_sh, lid]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_sh_me, acc_part]);
    SpvBuilder::push_inst(&mut b.code, 224, &[c_u2, c_u2, c_sem]);

    let is_lane0 = b.id(); let do_write = b.id();
    SpvBuilder::push_inst(&mut b.code, 170, &[t_bool, is_lane0, lane, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 167, &[t_bool, do_write, is_lane0, r_valid]);
    SpvBuilder::push_inst(&mut b.code, 247, &[lbl_done, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[do_write, lbl_write_out, lbl_done]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_write_out]);
    let sh_base = b.id();
    SpvBuilder::push_inst(&mut b.code, 196, &[t_u32, sh_base, row_local, c_u4]);
    let p_s0 = b.id(); let mut sum_id = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, p_s0, v_sh, sh_base]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, sum_id, p_s0]);
    for l in 1..16usize {
        let si = b.id(); let ps = b.id(); let sv = b.id(); let ns = b.id();
        SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, si, sh_base, u_consts[l]]);
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_wg_f32, ps, v_sh, si]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, sv, ps]);
        SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, ns, sum_id, sv]);
        sum_id = ns;
    }
    let y_idx = if is_down_accum {
        r
    } else {
        let y_off = b.id(); let yi = b.id();
        SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, y_off, wgy, pc3]);
        SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, yi, y_off, r]);
        yi
    };
    let p_yr = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_yr, v_y, c_i0, y_idx]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_yr, sum_id]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_done]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_done]);
    SpvBuilder::push_inst(&mut b.code, 253, &[]);
    SpvBuilder::push_inst(&mut b.code, 56, &[]);
    b.finish()
}

// ============================================================================
// 2. Dynamic Vulkan 1.0 Compute Loader & Execution Engine (0 External Crates)
// ============================================================================

#[derive(Debug, Clone)]
pub struct VulkanDeviceInfo {
    pub name: String,
    pub api_version: String,
    pub device_type: String,
    pub compute_queue_family: u32,
}

#[derive(Debug, Clone)]
pub struct VulkanBenchResult {
    pub device_name: String,
    pub rows: usize,
    pub cols: usize,
    pub quant: &'static str,
    pub avg_ms: f64,
    pub gmac_s: f64,
    pub max_abs_err: f32,
}

#[cfg(target_arch = "wasm32")]
pub fn probe_vulkan() -> Result<VulkanDeviceInfo, String> {
    Err("Vulkan native FFI is not available on wasm32 (use WebGPU WGSL)".to_string())
}

#[cfg(not(target_arch = "wasm32"))]
mod native_vk {
    use super::*;
    use std::ptr;
    use std::time::Instant;

    type VkResult = i32;
    type VkFlags = u32;
    type VkDeviceSize = u64;
    type VkInstance = *mut c_void;
    type VkPhysicalDevice = *mut c_void;
    type VkDevice = *mut c_void;
    type VkQueue = *mut c_void;
    type VkCommandBuffer = *mut c_void;
    type VkBuffer = u64;
    type VkDeviceMemory = u64;
    type VkDescriptorSetLayout = u64;
    type VkDescriptorPool = u64;
    type VkDescriptorSet = u64;
    type VkPipelineLayout = u64;
    type VkShaderModule = u64;
    type VkPipeline = u64;
    type VkCommandPool = u64;
    type VkFence = u64;

    const VK_SUCCESS: VkResult = 0;
    const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
    const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
    const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
    const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
    const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
    const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
    const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
    const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
    const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
    const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
    const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
    const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
    const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
    const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
    const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
    const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
    const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
    const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
    const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;

    const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
    const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x0000_0020;
    const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
    const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
    const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;
    const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: u32 = 0x0000_0008;
    const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
    const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;
    const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
    const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: u32 = 0x0000_0800;
    const VK_ACCESS_SHADER_READ_BIT: u32 = 0x0000_0020;
    const VK_ACCESS_SHADER_WRITE_BIT: u32 = 0x0000_0040;
    const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x0000_0002;
    const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x0000_0001;

    #[repr(C)]
    struct VkMemoryBarrier {
        s_type: u32,
        p_next: *const c_void,
        src_access_mask: VkFlags,
        dst_access_mask: VkFlags,
    }

    #[repr(C)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_application_name: *const u8,
        application_version: u32,
        p_engine_name: *const u8,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const u8,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const u8,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkPhysicalDeviceProperties {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: u32,
        device_name: [u8; 256],
        pipeline_cache_uuid: [u8; 16],
        _limits_and_sparse: [u8; 560], // safe upper bound (>= sizeof(VkPhysicalDeviceProperties))
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkQueueFamilyProperties {
        queue_flags: VkFlags,
        queue_count: u32,
        timestamp_valid_bits: u32,
        min_image_transfer_granularity: [u32; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryType {
        property_flags: VkFlags,
        heap_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryHeap {
        size: VkDeviceSize,
        flags: VkFlags,
    }

    #[repr(C)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [VkMemoryType; 32],
        memory_heap_count: u32,
        memory_heaps: [VkMemoryHeap; 16],
    }

    #[repr(C)]
    struct VkDeviceQueueCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_family_index: u32,
        queue_count: u32,
        p_queue_priorities: *const f32,
    }

    #[repr(C)]
    struct VkDeviceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_create_info_count: u32,
        p_queue_create_infos: *const VkDeviceQueueCreateInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const u8,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const u8,
        p_enabled_features: *const c_void,
    }

    #[repr(C)]
    struct VkBufferCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        size: VkDeviceSize,
        usage: VkFlags,
        sharing_mode: u32,
        queue_family_index_count: u32,
        p_queue_family_indices: *const u32,
    }

    #[repr(C)]
    struct VkMemoryRequirements {
        size: VkDeviceSize,
        alignment: VkDeviceSize,
        memory_type_bits: u32,
    }

    #[repr(C)]
    struct VkMemoryAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        allocation_size: VkDeviceSize,
        memory_type_index: u32,
    }

    #[repr(C)]
    struct VkDescriptorSetLayoutBinding {
        binding: u32,
        descriptor_type: u32,
        descriptor_count: u32,
        stage_flags: VkFlags,
        p_immutable_samplers: *const u64,
    }

    #[repr(C)]
    struct VkDescriptorSetLayoutCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        binding_count: u32,
        p_bindings: *const VkDescriptorSetLayoutBinding,
    }

    #[repr(C)]
    struct VkPushConstantRange {
        stage_flags: VkFlags,
        offset: u32,
        size: u32,
    }

    #[repr(C)]
    struct VkPipelineLayoutCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        set_layout_count: u32,
        p_set_layouts: *const VkDescriptorSetLayout,
        push_constant_range_count: u32,
        p_push_constant_ranges: *const VkPushConstantRange,
    }

    #[repr(C)]
    struct VkShaderModuleCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        code_size: usize,
        p_code: *const u32,
    }

    #[repr(C)]
    struct VkPipelineShaderStageCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        stage: VkFlags,
        module: VkShaderModule,
        p_name: *const u8,
        p_specialization_info: *const c_void,
    }

    #[repr(C)]
    struct VkComputePipelineCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        stage: VkPipelineShaderStageCreateInfo,
        layout: VkPipelineLayout,
        base_pipeline_handle: VkPipeline,
        base_pipeline_index: i32,
    }

    #[repr(C)]
    struct VkDescriptorPoolSize {
        descriptor_type: u32,
        descriptor_count: u32,
    }

    #[repr(C)]
    struct VkDescriptorPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        max_sets: u32,
        pool_size_count: u32,
        p_pool_sizes: *const VkDescriptorPoolSize,
    }

    #[repr(C)]
    struct VkDescriptorSetAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        descriptor_pool: VkDescriptorPool,
        descriptor_set_count: u32,
        p_set_layouts: *const VkDescriptorSetLayout,
    }

    #[repr(C)]
    struct VkDescriptorBufferInfo {
        buffer: VkBuffer,
        offset: VkDeviceSize,
        range: VkDeviceSize,
    }

    #[repr(C)]
    struct VkWriteDescriptorSet {
        s_type: u32,
        p_next: *const c_void,
        dst_set: VkDescriptorSet,
        dst_binding: u32,
        dst_array_element: u32,
        descriptor_count: u32,
        descriptor_type: u32,
        p_image_info: *const c_void,
        p_buffer_info: *const VkDescriptorBufferInfo,
        p_texel_buffer_view: *const u64,
    }

    #[repr(C)]
    struct VkCommandPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_family_index: u32,
    }

    #[repr(C)]
    struct VkCommandBufferAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        command_pool: VkCommandPool,
        level: u32,
        command_buffer_count: u32,
    }

    #[repr(C)]
    struct VkCommandBufferBeginInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        p_inheritance_info: *const c_void,
    }

    #[repr(C)]
    struct VkSubmitInfo {
        s_type: u32,
        p_next: *const c_void,
        wait_semaphore_count: u32,
        p_wait_semaphores: *const u64,
        p_wait_dst_stage_mask: *const VkFlags,
        command_buffer_count: u32,
        p_command_buffers: *const VkCommandBuffer,
        signal_semaphore_count: u32,
        p_signal_semaphores: *const u64,
    }

    // Dynamic library FFI (0 external crates!)
    #[cfg(windows)]
    extern "system" {
        fn LoadLibraryA(name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, proc_name: *const u8) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    #[cfg(unix)]
    extern "C" {
        fn dlopen(filename: *const u8, flag: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }

    struct DynLib(*mut c_void);

    impl DynLib {
        fn load_vulkan() -> Result<Self, String> {
            #[cfg(windows)]
            {
                let h = unsafe { LoadLibraryA(b"vulkan-1.dll\0".as_ptr()) };
                if h.is_null() {
                    return Err("vulkan-1.dll not found".to_string());
                }
                Ok(Self(h))
            }
            #[cfg(all(unix, not(target_os = "macos")))]
            {
                const RTLD_NOW: i32 = 2;
                for name in [b"libvulkan.so.1\0".as_slice(), b"libvulkan.so\0".as_slice()] {
                    let h = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
                    if !h.is_null() {
                        return Ok(Self(h));
                    }
                }
                Err("libvulkan.so.1 not found".to_string())
            }
            #[cfg(target_os = "macos")]
            {
                const RTLD_NOW: i32 = 2;
                for name in [
                    b"libvulkan.1.dylib\0".as_slice(),
                    b"libMoltenVK.dylib\0".as_slice(),
                ] {
                    let h = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
                    if !h.is_null() {
                        return Ok(Self(h));
                    }
                }
                Err("libvulkan.1.dylib / MoltenVK not found".to_string())
            }
        }

        unsafe fn sym(&self, name_nul: &[u8]) -> *mut c_void {
            #[cfg(windows)]
            {
                GetProcAddress(self.0, name_nul.as_ptr())
            }
            #[cfg(unix)]
            {
                dlsym(self.0, name_nul.as_ptr())
            }
        }
    }

    impl Drop for DynLib {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    #[cfg(windows)]
                    let _ = FreeLibrary(self.0);
                    #[cfg(unix)]
                    let _ = dlclose(self.0);
                }
            }
        }
    }

    macro_rules! load_vk_fn {
        ($get_proc:expr, $inst:expr, $name:literal, $ty:ty) => {{
            let p = ($get_proc)($inst, concat!($name, "\0").as_ptr());
            if p.is_null() {
                return Err(format!("missing Vulkan symbol {}", $name));
            }
            std::mem::transmute::<*mut c_void, $ty>(p)
        }};
    }

    type FnGetInstanceProcAddr = unsafe extern "system" fn(VkInstance, *const u8) -> *mut c_void;
    type FnCreateInstance = unsafe extern "system" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
    type FnDestroyInstance = unsafe extern "system" fn(VkInstance, *const c_void);
    type FnEnumPhysDevs = unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
    type FnGetPhysProps = unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
    type FnGetQueueFamProps = unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
    type FnGetMemProps = unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
    type FnCreateDevice = unsafe extern "system" fn(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult;
    type FnDestroyDevice = unsafe extern "system" fn(VkDevice, *const c_void);
    type FnGetDeviceQueue = unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue);
    type FnCreateBuffer = unsafe extern "system" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult;
    type FnDestroyBuffer = unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void);
    type FnGetBufMemReqs = unsafe extern "system" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
    type FnAllocMem = unsafe extern "system" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult;
    type FnFreeMem = unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void);
    type FnBindBufMem = unsafe extern "system" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
    type FnMapMem = unsafe extern "system" fn(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, *mut *mut c_void) -> VkResult;
    type FnUnmapMem = unsafe extern "system" fn(VkDevice, VkDeviceMemory);
    type FnCreateDescSetLayout = unsafe extern "system" fn(VkDevice, *const VkDescriptorSetLayoutCreateInfo, *const c_void, *mut VkDescriptorSetLayout) -> VkResult;
    type FnDestroyDescSetLayout = unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
    type FnCreateDescPool = unsafe extern "system" fn(VkDevice, *const VkDescriptorPoolCreateInfo, *const c_void, *mut VkDescriptorPool) -> VkResult;
    type FnDestroyDescPool = unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void);
    type FnAllocDescSets = unsafe extern "system" fn(VkDevice, *const VkDescriptorSetAllocateInfo, *mut VkDescriptorSet) -> VkResult;
    type FnUpdateDescSets = unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
    type FnCreatePipeLayout = unsafe extern "system" fn(VkDevice, *const VkPipelineLayoutCreateInfo, *const c_void, *mut VkPipelineLayout) -> VkResult;
    type FnDestroyPipeLayout = unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void);
    type FnCreateShaderMod = unsafe extern "system" fn(VkDevice, *const VkShaderModuleCreateInfo, *const c_void, *mut VkShaderModule) -> VkResult;
    type FnDestroyShaderMod = unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void);
    type FnCreateComputePipes = unsafe extern "system" fn(VkDevice, u64, u32, *const VkComputePipelineCreateInfo, *const c_void, *mut VkPipeline) -> VkResult;
    type FnDestroyPipe = unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void);
    type FnCreateCmdPool = unsafe extern "system" fn(VkDevice, *const VkCommandPoolCreateInfo, *const c_void, *mut VkCommandPool) -> VkResult;
    type FnDestroyCmdPool = unsafe extern "system" fn(VkDevice, VkCommandPool, *const c_void);
    type FnAllocCmdBufs = unsafe extern "system" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult;
    type FnBeginCmdBuf = unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
    type FnEndCmdBuf = unsafe extern "system" fn(VkCommandBuffer) -> VkResult;
    type FnCmdBindPipe = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline);
    type FnCmdBindDescSets = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipelineLayout, u32, u32, *const VkDescriptorSet, u32, *const u32);
    type FnCmdPushConsts = unsafe extern "system" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
    type FnCmdDispatch = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32);
    type FnCmdPipelineBarrier = unsafe extern "system" fn(
        VkCommandBuffer,
        VkFlags,
        VkFlags,
        VkFlags,
        u32,
        *const VkMemoryBarrier,
        u32,
        *const c_void,
        u32,
        *const c_void,
    );
    type FnQueueSubmit = unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
    type FnQueueWaitIdle = unsafe extern "system" fn(VkQueue) -> VkResult;

    struct VkFns {
        destroy_instance: FnDestroyInstance,
        destroy_device: FnDestroyDevice,
        create_buffer: FnCreateBuffer,
        destroy_buffer: FnDestroyBuffer,
        get_buf_mem_reqs: FnGetBufMemReqs,
        alloc_mem: FnAllocMem,
        free_mem: FnFreeMem,
        bind_buf_mem: FnBindBufMem,
        map_mem: FnMapMem,
        unmap_mem: FnUnmapMem,
        destroy_desc_set_layout: FnDestroyDescSetLayout,
        destroy_desc_pool: FnDestroyDescPool,
        alloc_desc_sets: FnAllocDescSets,
        update_desc_sets: FnUpdateDescSets,
        destroy_pipe_layout: FnDestroyPipeLayout,
        destroy_pipe: FnDestroyPipe,
        destroy_cmd_pool: FnDestroyCmdPool,
        begin_cmd_buf: FnBeginCmdBuf,
        end_cmd_buf: FnEndCmdBuf,
        cmd_bind_pipe: FnCmdBindPipe,
        cmd_bind_desc_sets: FnCmdBindDescSets,
        cmd_push_consts: FnCmdPushConsts,
        cmd_dispatch: FnCmdDispatch,
        cmd_pipeline_barrier: FnCmdPipelineBarrier,
        queue_submit: FnQueueSubmit,
        queue_wait_idle: FnQueueWaitIdle,
    }

    struct HostBuffer {
        buf: VkBuffer,
        mem: VkDeviceMemory,
        size: u64,
        mapped: *mut u8,
    }

    pub struct VulkanMatrix {
        qs: HostBuffer,
        scales: HostBuffer,
        desc_set: VkDescriptorSet,
        pub rows: usize,
        pub cols_pad: usize,
        pub bpr: usize,
        pub is_q4: bool,
    }

    pub struct VulkanComputeContext {
        _lib: DynLib,
        instance: VkInstance,
        device: VkDevice,
        queue: VkQueue,
        mem_props: VkPhysicalDeviceMemoryProperties,
        desc_layout: VkDescriptorSetLayout,
        desc_pool: VkDescriptorPool,
        pipe_layout: VkPipelineLayout,
        pipe_q4: VkPipeline,
        pipe_q8: VkPipeline,
        cmd_pool: VkCommandPool,
        cmd_buf: VkCommandBuffer,
        x_buf: HostBuffer,
        y_buf: HostBuffer,
        fns: VkFns,
        pub info: VulkanDeviceInfo,
    }

    fn cstr_to_string(buf: &[u8]) -> String {
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..len]).into_owned()
    }

    fn device_type_name(t: u32) -> &'static str {
        match t {
            1 => "Integrated GPU",
            2 => "Discrete GPU",
            3 => "Virtual GPU",
            4 => "CPU/Software",
            _ => "Other",
        }
    }

    impl VulkanComputeContext {
        pub fn new(max_x_elems: usize, max_y_elems: usize) -> Result<Self, String> {
            unsafe {
                let lib = DynLib::load_vulkan()?;
                let gipa_ptr = lib.sym(b"vkGetInstanceProcAddr\0");
                if gipa_ptr.is_null() {
                    return Err("vkGetInstanceProcAddr not found in Vulkan loader".into());
                }
                let get_proc: FnGetInstanceProcAddr = std::mem::transmute(gipa_ptr);
                let create_instance = load_vk_fn!(get_proc, ptr::null_mut(), "vkCreateInstance", FnCreateInstance);

                let app_info = VkApplicationInfo {
                    s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                    p_next: ptr::null(),
                    p_application_name: b"bitnet-tryte\0".as_ptr(),
                    application_version: 1,
                    p_engine_name: b"bitnet-tryte-vk\0".as_ptr(),
                    engine_version: 1,
                    api_version: (1 << 22) | (0 << 12), // Vulkan 1.0
                };
                let inst_ci = VkInstanceCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    p_application_info: &app_info,
                    enabled_layer_count: 0,
                    pp_enabled_layer_names: ptr::null(),
                    enabled_extension_count: 0,
                    pp_enabled_extension_names: ptr::null(),
                };
                let mut instance: VkInstance = ptr::null_mut();
                let rc = create_instance(&inst_ci, ptr::null(), &mut instance);
                if rc != VK_SUCCESS || instance.is_null() {
                    return Err(format!("vkCreateInstance failed (VkResult={rc})"));
                }

                let destroy_instance = load_vk_fn!(get_proc, instance, "vkDestroyInstance", FnDestroyInstance);
                let enum_phys = load_vk_fn!(get_proc, instance, "vkEnumeratePhysicalDevices", FnEnumPhysDevs);
                let get_phys_props = load_vk_fn!(get_proc, instance, "vkGetPhysicalDeviceProperties", FnGetPhysProps);
                let get_qfam_props = load_vk_fn!(get_proc, instance, "vkGetPhysicalDeviceQueueFamilyProperties", FnGetQueueFamProps);
                let get_mem_props = load_vk_fn!(get_proc, instance, "vkGetPhysicalDeviceMemoryProperties", FnGetMemProps);
                let create_device = load_vk_fn!(get_proc, instance, "vkCreateDevice", FnCreateDevice);

                let mut dev_count = 0u32;
                let _ = enum_phys(instance, &mut dev_count, ptr::null_mut());
                if dev_count == 0 {
                    destroy_instance(instance, ptr::null());
                    return Err("no Vulkan physical devices found".into());
                }
                let mut devs = vec![ptr::null_mut(); dev_count as usize];
                let rc = enum_phys(instance, &mut dev_count, devs.as_mut_ptr());
                if rc != VK_SUCCESS || devs.is_empty() {
                    destroy_instance(instance, ptr::null());
                    return Err(format!("vkEnumeratePhysicalDevices failed ({rc})"));
                }

                // Prefer Discrete GPU > Integrated GPU > Virtual GPU > CPU with a compute queue
                let mut chosen: Option<(VkPhysicalDevice, VkPhysicalDeviceProperties, u32, i32)> = None;
                for &pd in &devs {
                    let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
                    get_phys_props(pd, &mut props);
                    let mut qf_cnt = 0u32;
                    get_qfam_props(pd, &mut qf_cnt, ptr::null_mut());
                    if qf_cnt == 0 {
                        continue;
                    }
                    let mut qfs = vec![std::mem::zeroed::<VkQueueFamilyProperties>(); qf_cnt as usize];
                    get_qfam_props(pd, &mut qf_cnt, qfs.as_mut_ptr());
                    if let Some((qidx, _)) = qfs
                        .iter()
                        .enumerate()
                        .find(|(_, q)| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0 && q.queue_count > 0)
                    {
                        let score = match props.device_type {
                            2 => 100,
                            1 => 80,
                            3 => 40,
                            4 => 10,
                            _ => 5,
                        };
                        if chosen.as_ref().map_or(true, |c| score > c.3) {
                            chosen = Some((pd, props, qidx as u32, score));
                        }
                    }
                }
                let (phys_dev, props, qfam_idx, _) = match chosen {
                    Some(c) => c,
                    None => {
                        destroy_instance(instance, ptr::null());
                        return Err("no Vulkan device with a compute queue family found".into());
                    }
                };

                let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
                get_mem_props(phys_dev, &mut mem_props);

                let prio = 1.0f32;
                let qci = VkDeviceQueueCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    queue_family_index: qfam_idx,
                    queue_count: 1,
                    p_queue_priorities: &prio,
                };
                let dci = VkDeviceCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    queue_create_info_count: 1,
                    p_queue_create_infos: &qci,
                    enabled_layer_count: 0,
                    pp_enabled_layer_names: ptr::null(),
                    enabled_extension_count: 0,
                    pp_enabled_extension_names: ptr::null(),
                    p_enabled_features: ptr::null(),
                };
                let mut device: VkDevice = ptr::null_mut();
                let rc = create_device(phys_dev, &dci, ptr::null(), &mut device);
                if rc != VK_SUCCESS || device.is_null() {
                    destroy_instance(instance, ptr::null());
                    return Err(format!("vkCreateDevice failed ({rc})"));
                }

                let destroy_device = load_vk_fn!(get_proc, instance, "vkDestroyDevice", FnDestroyDevice);
                let get_device_queue = load_vk_fn!(get_proc, instance, "vkGetDeviceQueue", FnGetDeviceQueue);
                let create_buffer = load_vk_fn!(get_proc, instance, "vkCreateBuffer", FnCreateBuffer);
                let destroy_buffer = load_vk_fn!(get_proc, instance, "vkDestroyBuffer", FnDestroyBuffer);
                let get_buf_mem_reqs = load_vk_fn!(get_proc, instance, "vkGetBufferMemoryRequirements", FnGetBufMemReqs);
                let alloc_mem = load_vk_fn!(get_proc, instance, "vkAllocateMemory", FnAllocMem);
                let free_mem = load_vk_fn!(get_proc, instance, "vkFreeMemory", FnFreeMem);
                let bind_buf_mem = load_vk_fn!(get_proc, instance, "vkBindBufferMemory", FnBindBufMem);
                let map_mem = load_vk_fn!(get_proc, instance, "vkMapMemory", FnMapMem);
                let unmap_mem = load_vk_fn!(get_proc, instance, "vkUnmapMemory", FnUnmapMem);
                let create_desc_set_layout = load_vk_fn!(get_proc, instance, "vkCreateDescriptorSetLayout", FnCreateDescSetLayout);
                let destroy_desc_set_layout = load_vk_fn!(get_proc, instance, "vkDestroyDescriptorSetLayout", FnDestroyDescSetLayout);
                let create_desc_pool = load_vk_fn!(get_proc, instance, "vkCreateDescriptorPool", FnCreateDescPool);
                let destroy_desc_pool = load_vk_fn!(get_proc, instance, "vkDestroyDescriptorPool", FnDestroyDescPool);
                let alloc_desc_sets = load_vk_fn!(get_proc, instance, "vkAllocateDescriptorSets", FnAllocDescSets);
                let update_desc_sets = load_vk_fn!(get_proc, instance, "vkUpdateDescriptorSets", FnUpdateDescSets);
                let create_pipe_layout = load_vk_fn!(get_proc, instance, "vkCreatePipelineLayout", FnCreatePipeLayout);
                let destroy_pipe_layout = load_vk_fn!(get_proc, instance, "vkDestroyPipelineLayout", FnDestroyPipeLayout);
                let create_shader_mod = load_vk_fn!(get_proc, instance, "vkCreateShaderModule", FnCreateShaderMod);
                let destroy_shader_mod = load_vk_fn!(get_proc, instance, "vkDestroyShaderModule", FnDestroyShaderMod);
                let create_compute_pipes = load_vk_fn!(get_proc, instance, "vkCreateComputePipelines", FnCreateComputePipes);
                let destroy_pipe = load_vk_fn!(get_proc, instance, "vkDestroyPipeline", FnDestroyPipe);
                let create_cmd_pool = load_vk_fn!(get_proc, instance, "vkCreateCommandPool", FnCreateCmdPool);
                let destroy_cmd_pool = load_vk_fn!(get_proc, instance, "vkDestroyCommandPool", FnDestroyCmdPool);
                let alloc_cmd_bufs = load_vk_fn!(get_proc, instance, "vkAllocateCommandBuffers", FnAllocCmdBufs);
                let begin_cmd_buf = load_vk_fn!(get_proc, instance, "vkBeginCommandBuffer", FnBeginCmdBuf);
                let end_cmd_buf = load_vk_fn!(get_proc, instance, "vkEndCommandBuffer", FnEndCmdBuf);
                let cmd_bind_pipe = load_vk_fn!(get_proc, instance, "vkCmdBindPipeline", FnCmdBindPipe);
                let cmd_bind_desc_sets = load_vk_fn!(get_proc, instance, "vkCmdBindDescriptorSets", FnCmdBindDescSets);
                let cmd_push_consts = load_vk_fn!(get_proc, instance, "vkCmdPushConstants", FnCmdPushConsts);
                let cmd_dispatch = load_vk_fn!(get_proc, instance, "vkCmdDispatch", FnCmdDispatch);
                let cmd_pipeline_barrier = load_vk_fn!(get_proc, instance, "vkCmdPipelineBarrier", FnCmdPipelineBarrier);
                let queue_submit = load_vk_fn!(get_proc, instance, "vkQueueSubmit", FnQueueSubmit);
                let queue_wait_idle = load_vk_fn!(get_proc, instance, "vkQueueWaitIdle", FnQueueWaitIdle);

                let mut queue: VkQueue = ptr::null_mut();
                get_device_queue(device, qfam_idx, 0, &mut queue);

                // Descriptor set layout: 4 storage buffers (qs, scales, x, y)
                let bindings = [0u32, 1, 2, 3].map(|binding| VkDescriptorSetLayoutBinding {
                    binding,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    p_immutable_samplers: ptr::null(),
                });
                let dsl_ci = VkDescriptorSetLayoutCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    binding_count: bindings.len() as u32,
                    p_bindings: bindings.as_ptr(),
                };
                let mut desc_layout: VkDescriptorSetLayout = 0;
                let rc = create_desc_set_layout(device, &dsl_ci, ptr::null(), &mut desc_layout);
                if rc != VK_SUCCESS {
                    return Err(format!("vkCreateDescriptorSetLayout failed ({rc})"));
                }

                // Pipeline layout with 40-byte unified push constants (10 u32)
                let pc_range = VkPushConstantRange {
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    offset: 0,
                    size: VK_PC_BYTES,
                };
                let pl_ci = VkPipelineLayoutCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    set_layout_count: 1,
                    p_set_layouts: &desc_layout,
                    push_constant_range_count: 1,
                    p_push_constant_ranges: &pc_range,
                };
                let mut pipe_layout: VkPipelineLayout = 0;
                let rc = create_pipe_layout(device, &pl_ci, ptr::null(), &mut pipe_layout);
                if rc != VK_SUCCESS {
                    return Err(format!("vkCreatePipelineLayout failed ({rc})"));
                }

                // Compile Q4_32 & Q8_32 SPIR-V 1.0 compute pipelines!
                let build_pipe = |is_q4: bool| -> Result<VkPipeline, String> {
                    let spv = emit_matvec_spirv(is_q4);
                    let sm_ci = VkShaderModuleCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        code_size: spv.len() * 4,
                        p_code: spv.as_ptr(),
                    };
                    let mut sm: VkShaderModule = 0;
                    let rc = create_shader_mod(device, &sm_ci, ptr::null(), &mut sm);
                    if rc != VK_SUCCESS {
                        return Err(format!("vkCreateShaderModule failed ({rc})"));
                    }
                    let cp_ci = VkComputePipelineCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        stage: VkPipelineShaderStageCreateInfo {
                            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                            p_next: ptr::null(),
                            flags: 0,
                            stage: VK_SHADER_STAGE_COMPUTE_BIT,
                            module: sm,
                            p_name: b"main\0".as_ptr(),
                            p_specialization_info: ptr::null(),
                        },
                        layout: pipe_layout,
                        base_pipeline_handle: 0,
                        base_pipeline_index: -1,
                    };
                    let mut pipe: VkPipeline = 0;
                    let rc = create_compute_pipes(device, 0, 1, &cp_ci, ptr::null(), &mut pipe);
                    destroy_shader_mod(device, sm, ptr::null());
                    if rc != VK_SUCCESS {
                        return Err(format!("vkCreateComputePipelines failed ({rc})"));
                    }
                    Ok(pipe)
                };
                let pipe_q4 = build_pipe(true)?;
                let pipe_q8 = build_pipe(false)?;

                // Descriptor pool (up to 64 matrices)
                let pool_sz = VkDescriptorPoolSize {
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 64 * 4,
                };
                let dp_ci = VkDescriptorPoolCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    max_sets: 64,
                    pool_size_count: 1,
                    p_pool_sizes: &pool_sz,
                };
                let mut desc_pool: VkDescriptorPool = 0;
                let rc = create_desc_pool(device, &dp_ci, ptr::null(), &mut desc_pool);
                if rc != VK_SUCCESS {
                    return Err(format!("vkCreateDescriptorPool failed ({rc})"));
                }

                // Command pool & reusable command buffer
                let cp_ci = VkCommandPoolCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                    queue_family_index: qfam_idx,
                };
                let mut cmd_pool: VkCommandPool = 0;
                let rc = create_cmd_pool(device, &cp_ci, ptr::null(), &mut cmd_pool);
                if rc != VK_SUCCESS {
                    return Err(format!("vkCreateCommandPool failed ({rc})"));
                }
                let cb_ai = VkCommandBufferAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    command_pool: cmd_pool,
                    level: 0,
                    command_buffer_count: 1,
                };
                let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
                let rc = alloc_cmd_bufs(device, &cb_ai, &mut cmd_buf);
                if rc != VK_SUCCESS {
                    return Err(format!("vkAllocateCommandBuffers failed ({rc})"));
                }

                let fns = VkFns {
                    destroy_instance,
                    destroy_device,
                    create_buffer,
                    destroy_buffer,
                    get_buf_mem_reqs,
                    alloc_mem,
                    free_mem,
                    bind_buf_mem,
                    map_mem,
                    unmap_mem,
                    destroy_desc_set_layout,
                    destroy_desc_pool,
                    alloc_desc_sets,
                    update_desc_sets,
                    destroy_pipe_layout,
                    destroy_pipe,
                    destroy_cmd_pool,
                    begin_cmd_buf,
                    end_cmd_buf,
                    cmd_bind_pipe,
                    cmd_bind_desc_sets,
                    cmd_push_consts,
                    cmd_dispatch,
                    cmd_pipeline_barrier,
                    queue_submit,
                    queue_wait_idle,
                };

                let x_buf = Self::alloc_host_buf_raw(device, &mem_props, &fns, (max_x_elems.max(64) * 4) as u64)?;
                let y_buf = Self::alloc_cached_host_buf_raw(device, &mem_props, &fns, (max_y_elems.max(64) * 4) as u64)?;

                let api_maj = props.api_version >> 22;
                let api_min = (props.api_version >> 12) & 0x3FF;
                let api_pat = props.api_version & 0xFFF;
                let info = VulkanDeviceInfo {
                    name: cstr_to_string(&props.device_name),
                    api_version: format!("{api_maj}.{api_min}.{api_pat}"),
                    device_type: device_type_name(props.device_type).to_string(),
                    compute_queue_family: qfam_idx,
                };

                Ok(Self {
                    _lib: lib,
                    instance,
                    device,
                    queue,
                    mem_props,
                    desc_layout,
                    desc_pool,
                    pipe_layout,
                    pipe_q4,
                    pipe_q8,
                    cmd_pool,
                    cmd_buf,
                    x_buf,
                    y_buf,
                    fns,
                    info,
                })
            }
        }

        fn find_mem_type(mem_props: &VkPhysicalDeviceMemoryProperties, type_bits: u32, req_flags: u32) -> Option<u32> {
            for i in 0..mem_props.memory_type_count.min(32) {
                if (type_bits & (1u32 << i)) != 0
                    && (mem_props.memory_types[i as usize].property_flags & req_flags) == req_flags
                {
                    return Some(i);
                }
            }
            None
        }

        unsafe fn alloc_host_buf_with_pref(
            device: VkDevice,
            mem_props: &VkPhysicalDeviceMemoryProperties,
            fns: &VkFns,
            size: u64,
            prefer_cached: bool,
        ) -> Result<HostBuffer, String> {
            let bci = VkBufferCreateInfo {
                s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                size: size.max(16),
                usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: ptr::null(),
            };
            let mut buf: VkBuffer = 0;
            let rc = (fns.create_buffer)(device, &bci, ptr::null(), &mut buf);
            if rc != VK_SUCCESS {
                return Err(format!("vkCreateBuffer failed ({rc})"));
            }
            let mut reqs: VkMemoryRequirements = std::mem::zeroed();
            (fns.get_buf_mem_reqs)(device, buf, &mut reqs);
            let mem_idx = if prefer_cached {
                Self::find_mem_type(
                    mem_props,
                    reqs.memory_type_bits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                        | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                        | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                )
                .or_else(|| {
                    Self::find_mem_type(
                        mem_props,
                        reqs.memory_type_bits,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                            | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    )
                })
                .or_else(|| {
                    Self::find_mem_type(
                        mem_props,
                        reqs.memory_type_bits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    )
                })
            } else {
                Self::find_mem_type(
                    mem_props,
                    reqs.memory_type_bits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                        | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                        | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                )
                .or_else(|| {
                    Self::find_mem_type(
                        mem_props,
                        reqs.memory_type_bits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    )
                })
            }
            .or_else(|| Self::find_mem_type(mem_props, reqs.memory_type_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            .ok_or_else(|| "no HOST_VISIBLE Vulkan memory type available".to_string())?;
            let mai = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: ptr::null(),
                allocation_size: reqs.size,
                memory_type_index: mem_idx,
            };
            let mut mem: VkDeviceMemory = 0;
            let rc = (fns.alloc_mem)(device, &mai, ptr::null(), &mut mem);
            if rc != VK_SUCCESS {
                (fns.destroy_buffer)(device, buf, ptr::null());
                return Err(format!("vkAllocateMemory failed ({rc})"));
            }
            let rc = (fns.bind_buf_mem)(device, buf, mem, 0);
            if rc != VK_SUCCESS {
                (fns.free_mem)(device, mem, ptr::null());
                (fns.destroy_buffer)(device, buf, ptr::null());
                return Err(format!("vkBindBufferMemory failed ({rc})"));
            }
            let mut mapped: *mut c_void = ptr::null_mut();
            let rc = (fns.map_mem)(device, mem, 0, size.max(16), 0, &mut mapped);
            if rc != VK_SUCCESS || mapped.is_null() {
                (fns.free_mem)(device, mem, ptr::null());
                (fns.destroy_buffer)(device, buf, ptr::null());
                return Err(format!("vkMapMemory failed ({rc})"));
            }
            Ok(HostBuffer {
                buf,
                mem,
                size: size.max(16),
                mapped: mapped as *mut u8,
            })
        }

        unsafe fn alloc_host_buf_raw(
            device: VkDevice,
            mem_props: &VkPhysicalDeviceMemoryProperties,
            fns: &VkFns,
            size: u64,
        ) -> Result<HostBuffer, String> {
            Self::alloc_host_buf_with_pref(device, mem_props, fns, size, false)
        }

        unsafe fn alloc_cached_host_buf_raw(
            device: VkDevice,
            mem_props: &VkPhysicalDeviceMemoryProperties,
            fns: &VkFns,
            size: u64,
        ) -> Result<HostBuffer, String> {
            Self::alloc_host_buf_with_pref(device, mem_props, fns, size, true)
        }

        unsafe fn destroy_host_buf(&self, hb: &HostBuffer) {
            (self.fns.unmap_mem)(self.device, hb.mem);
            (self.fns.destroy_buffer)(self.device, hb.buf, ptr::null());
            (self.fns.free_mem)(self.device, hb.mem, ptr::null());
        }

        pub fn upload_matrix(
            &mut self,
            rows: usize,
            cols_pad: usize,
            qs: &[u32],
            scales: &[f32],
            is_q4: bool,
        ) -> Result<VulkanMatrix, String> {
            unsafe {
                let qs_bytes = (qs.len() * 4) as u64;
                let sc_bytes = (scales.len() * 4) as u64;
                let qs_buf = Self::alloc_host_buf_raw(self.device, &self.mem_props, &self.fns, qs_bytes)?;
                let sc_buf = Self::alloc_host_buf_raw(self.device, &self.mem_props, &self.fns, sc_bytes)?;
                ptr::copy_nonoverlapping(qs.as_ptr() as *const u8, qs_buf.mapped, qs_bytes as usize);
                ptr::copy_nonoverlapping(scales.as_ptr() as *const u8, sc_buf.mapped, sc_bytes as usize);

                let ds_ai = VkDescriptorSetAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    descriptor_pool: self.desc_pool,
                    descriptor_set_count: 1,
                    p_set_layouts: &self.desc_layout,
                };
                let mut desc_set: VkDescriptorSet = 0;
                let rc = (self.fns.alloc_desc_sets)(self.device, &ds_ai, &mut desc_set);
                if rc != VK_SUCCESS {
                    self.destroy_host_buf(&qs_buf);
                    self.destroy_host_buf(&sc_buf);
                    return Err(format!("vkAllocateDescriptorSets failed ({rc})"));
                }

                let infos = [
                    VkDescriptorBufferInfo { buffer: qs_buf.buf, offset: 0, range: qs_buf.size },
                    VkDescriptorBufferInfo { buffer: sc_buf.buf, offset: 0, range: sc_buf.size },
                    VkDescriptorBufferInfo { buffer: self.x_buf.buf, offset: 0, range: self.x_buf.size },
                    VkDescriptorBufferInfo { buffer: self.y_buf.buf, offset: 0, range: self.y_buf.size },
                ];
                let writes = [0u32, 1, 2, 3].map(|bi| VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: desc_set,
                    dst_binding: bi,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: ptr::null(),
                    p_buffer_info: &infos[bi as usize],
                    p_texel_buffer_view: ptr::null(),
                });
                (self.fns.update_desc_sets)(self.device, writes.len() as u32, writes.as_ptr(), 0, ptr::null());

                Ok(VulkanMatrix {
                    qs: qs_buf,
                    scales: sc_buf,
                    desc_set,
                    rows,
                    cols_pad,
                    bpr: cols_pad / 32,
                    is_q4,
                })
            }
        }

        pub fn free_matrix(&self, mat: VulkanMatrix) {
            unsafe {
                self.destroy_host_buf(&mat.qs);
                self.destroy_host_buf(&mat.scales);
            }
        }

        pub fn matvec(&mut self, mat: &VulkanMatrix, x: &[f32], y: &mut [f32]) -> Result<(), String> {
            if x.len() * 4 > self.x_buf.size as usize || mat.rows * 4 > self.y_buf.size as usize {
                return Err("Vulkan x/y scratch buffer too small for matrix".into());
            }
            unsafe {
                ptr::copy_nonoverlapping(x.as_ptr() as *const u8, self.x_buf.mapped, x.len() * 4);
                if mat.cols_pad > x.len() {
                    ptr::write_bytes(self.x_buf.mapped.add(x.len() * 4), 0, (mat.cols_pad - x.len()) * 4);
                }

                let bi = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: ptr::null(),
                };
                let rc = (self.fns.begin_cmd_buf)(self.cmd_buf, &bi);
                if rc != VK_SUCCESS {
                    return Err(format!("vkBeginCommandBuffer failed ({rc})"));
                }
                let pipe = if mat.is_q4 { self.pipe_q4 } else { self.pipe_q8 };
                (self.fns.cmd_bind_pipe)(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                (self.fns.cmd_bind_desc_sets)(
                    self.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.pipe_layout,
                    0,
                    1,
                    &mat.desc_set,
                    0,
                    ptr::null(),
                );
                let pc = [mat.rows as u32, mat.cols_pad as u32, mat.bpr as u32, 0u32, 0, 0, 0, 0, 0, 0];
                (self.fns.cmd_push_consts)(
                    self.cmd_buf,
                    self.pipe_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    VK_PC_BYTES,
                    pc.as_ptr() as *const c_void,
                );
                let groups_x = (mat.rows as u32).div_ceil(4).max(1);
                (self.fns.cmd_dispatch)(self.cmd_buf, groups_x, 1, 1);
                let rc = (self.fns.end_cmd_buf)(self.cmd_buf);
                if rc != VK_SUCCESS {
                    return Err(format!("vkEndCommandBuffer failed ({rc})"));
                }

                let si = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: ptr::null(),
                    p_wait_dst_stage_mask: ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: &self.cmd_buf,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: ptr::null(),
                };
                let rc = (self.fns.queue_submit)(self.queue, 1, &si, 0);
                if rc != VK_SUCCESS {
                    return Err(format!("vkQueueSubmit failed ({rc})"));
                }
                let rc = (self.fns.queue_wait_idle)(self.queue);
                if rc != VK_SUCCESS {
                    return Err(format!("vkQueueWaitIdle failed ({rc})"));
                }

                let n = y.len().min(mat.rows);
                ptr::copy_nonoverlapping(self.y_buf.mapped, y.as_mut_ptr() as *mut u8, n * 4);
                Ok(())
            }
        }

        pub fn benchmark_matvec(
            &mut self,
            rows: usize,
            cols: usize,
            is_q4: bool,
            iters: usize,
        ) -> Result<VulkanBenchResult, String> {
            let cols_pad = cols.div_ceil(32) * 32;
            let bpr = cols_pad / 32;
            let mut w_f32 = vec![0.0f32; rows * cols_pad];
            for r in 0..rows {
                for c in 0..cols {
                    w_f32[r * cols_pad + c] = (((r.wrapping_mul(31).wrapping_add(c.wrapping_mul(17))) % 23) as f32 - 11.0) * 0.04;
                }
            }
            let x: Vec<f32> = (0..cols_pad)
                .map(|c| if c < cols { (((c * 13) % 19) as f32 - 9.0) * 0.08 } else { 0.0 })
                .collect();

            let mut qs_q8 = Vec::with_capacity(rows * bpr * 8);
            let mut sc_q8 = Vec::with_capacity(rows * bpr);
            for r in 0..rows {
                for blk in 0..bpr {
                    let base = r * cols_pad + blk * 32;
                    let mut amax = 0.0f32;
                    for i in 0..32 {
                        amax = amax.max(w_f32[base + i].abs());
                    }
                    let sc = amax / 127.0;
                    sc_q8.push(sc);
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    for wi in 0..8 {
                        let mut word = 0u32;
                        for k in 0..4 {
                            let q = (w_f32[base + wi * 4 + k] * inv).round().clamp(-127.0, 127.0) as i8;
                            word |= ((q as u8) as u32) << (k * 8);
                        }
                        qs_q8.push(word);
                    }
                }
            }
            let (qs, scales) = if is_q4 {
                let mut q4 = Vec::new();
                let mut sc4 = Vec::new();
                crate::tmac::convert_q8_32_to_q4_32(&qs_q8, &sc_q8, &mut q4, &mut sc4);
                (q4, sc4)
            } else {
                (qs_q8, sc_q8)
            };

            // CPU reference on the exact quantized weights
            let mut y_ref = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f32;
                for blk in 0..bpr {
                    let sc = scales[r * bpr + blk];
                    let xb = blk * 32;
                    let mut bs = 0.0f32;
                    if is_q4 {
                        for wi in 0..4 {
                            let w = qs[(r * bpr + blk) * 4 + wi];
                            for k in 0..8 {
                                let nib = ((w >> (k * 4)) & 0xF) as f32 - 8.0;
                                bs += nib * x[xb + wi * 8 + k];
                            }
                        }
                    } else {
                        for wi in 0..8 {
                            let w = qs[(r * bpr + blk) * 8 + wi];
                            for k in 0..4 {
                                let s = ((w >> (k * 8)) as u8) as i8 as f32;
                                bs += s * x[xb + wi * 4 + k];
                            }
                        }
                    }
                    acc += bs * sc;
                }
                y_ref[r] = acc;
            }

            let mat = self.upload_matrix(rows, cols_pad, &qs, &scales, is_q4)?;
            let mut y_gpu = vec![0.0f32; rows];
            // Warmup
            self.matvec(&mat, &x, &mut y_gpu)?;
            let mut max_err = 0.0f32;
            for r in 0..rows {
                max_err = max_err.max((y_gpu[r] - y_ref[r]).abs());
            }
            let n_it = iters.max(1);
            let t0 = Instant::now();
            for _ in 0..n_it {
                self.matvec(&mat, &x, &mut y_gpu)?;
            }
            let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (n_it as f64);
            let gmac_s = (rows as f64 * cols as f64) / (avg_ms * 1e6).max(1e-9);
            let device_name = self.info.name.clone();
            self.free_matrix(mat);

            Ok(VulkanBenchResult {
                device_name,
                rows,
                cols,
                quant: if is_q4 { "Q4_32" } else { "Q8_32" },
                avg_ms,
                gmac_s,
                max_abs_err: max_err,
            })
        }
    }

    impl Drop for VulkanComputeContext {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.fns.queue_wait_idle)(self.queue);
                self.destroy_host_buf(&self.x_buf);
                self.destroy_host_buf(&self.y_buf);
                (self.fns.destroy_cmd_pool)(self.device, self.cmd_pool, ptr::null());
                (self.fns.destroy_desc_pool)(self.device, self.desc_pool, ptr::null());
                (self.fns.destroy_pipe)(self.device, self.pipe_q4, ptr::null());
                (self.fns.destroy_pipe)(self.device, self.pipe_q8, ptr::null());
                (self.fns.destroy_pipe_layout)(self.device, self.pipe_layout, ptr::null());
                (self.fns.destroy_desc_set_layout)(self.device, self.desc_layout, ptr::null());
                (self.fns.destroy_device)(self.device, ptr::null());
                (self.fns.destroy_instance)(self.instance, ptr::null());
            }
        }
    }

    pub fn probe_vulkan_native() -> Result<VulkanDeviceInfo, String> {
        let ctx = VulkanComputeContext::new(64, 64)?;
        Ok(ctx.info.clone())
    }

    /// Resident Vulkan GPU LM-Head projector (`v0.23.0`) — keeps the full `vocab × d_model`
    /// output projection in `Q4_32` (or `Q8_32`) GPU memory and executes `logits = W_lm * x_norm`
    /// in a single SPIR-V 1.0 compute dispatch per token!
    pub struct VulkanLmHead {
        ctx: VulkanComputeContext,
        mat: Option<VulkanMatrix>,
        pub vocab_size: usize,
        pub d_model: usize,
        pub vram_bytes: usize,
        pub quant_label: &'static str,
    }

    impl VulkanLmHead {
        pub fn from_q8_32(
            vocab_size: usize,
            d_model: usize,
            qs_q8: &[u32],
            scales_q8: &[f32],
            use_q4: bool,
        ) -> Result<Self, String> {
            let cols_pad = d_model.div_ceil(32) * 32;
            let mut ctx = VulkanComputeContext::new(cols_pad.max(64), vocab_size.max(64))?;
            let (qs, scales, quant_label) = if use_q4 {
                let mut q4 = Vec::new();
                let mut sc4 = Vec::new();
                crate::tmac::convert_q8_32_to_q4_32(qs_q8, scales_q8, &mut q4, &mut sc4);
                (q4, sc4, "Q4_32")
            } else {
                (qs_q8.to_vec(), scales_q8.to_vec(), "Q8_32")
            };
            let vram_bytes = (qs.len() + scales.len()) * 4;
            let mat = ctx.upload_matrix(vocab_size, cols_pad, &qs, &scales, use_q4)?;
            Ok(Self {
                ctx,
                mat: Some(mat),
                vocab_size,
                d_model,
                vram_bytes,
                quant_label,
            })
        }

        pub fn device_name(&self) -> &str {
            &self.ctx.info.name
        }

        pub fn project(&mut self, x_norm: &[f32], logits: &mut [f32]) -> Result<(), String> {
            let mat = self.mat.as_ref().ok_or_else(|| "VulkanLmHead freed".to_string())?;
            self.ctx.matvec(mat, x_norm, logits)
        }
    }

    impl Drop for VulkanLmHead {
        fn drop(&mut self) {
            if let Some(m) = self.mat.take() {
                self.ctx.free_matrix(m);
            }
        }
    }

    // ========================================================================
    // 3. Full-Model Resident Vulkan SPIR-V 1.0 Transformer Engine (v0.24.0)
    // ========================================================================
    // Executes every layer (RMSNorm, Q/K/V, Bias, QK-Norm, RoPE, KV-Cache,
    // Online-Flash GQA Attention, Sub-Norm, Wo, Post-Norm, Residual, FFN
    // Gate+Up+Act+Down, Output Norm, Chunked LM-Head, Logit Softcap) inside
    // GPU VRAM with ONE `vkQueueSubmit` per token and 0 external crates!

    struct VkLayerMat {
        qs: HostBuffer,
        scales: HostBuffer,
        desc_set: VkDescriptorSet,
        rows: u32,
        cols_pad: u32,
        bpr: u32,
        y_off: u32,
        is_i2: bool,
    }

    struct VkDenseFfn {
        w_gate: VkLayerMat,
        w_up: VkLayerMat,
        ffn_sub_norm_ds: Option<VkDescriptorSet>,
        w_down: VkLayerMat,
    }

    struct VkMoeFfn {
        n_experts: u32,
        top_k: u32,
        d_ff_exp: u32,
        d_ff_exp_pad: u32,
        norm_weights: u32,
        weights_scale_u: u32,
        router_ds: VkDescriptorSet,
        gate_all: VkLayerMat,
        up_all: VkLayerMat,
        down_all: VkLayerMat,
        shared: Option<Box<VkDenseFfn>>,
    }

    enum VkLayerFfn {
        Dense(VkDenseFfn),
        Moe(VkMoeFfn),
    }

    struct VkLayer {
        attn_norm_ds: Option<VkDescriptorSet>,
        wq: VkLayerMat,
        wk: VkLayerMat,
        wv: VkLayerMat,
        q_bias_ds: Option<VkDescriptorSet>,
        k_bias_ds: Option<VkDescriptorSet>,
        v_bias_ds: Option<VkDescriptorSet>,
        q_norm_ds: Option<(VkDescriptorSet, u32, u32)>,
        k_norm_ds: Option<(VkDescriptorSet, u32, u32)>,
        rope_q_ds: VkDescriptorSet,
        rope_k_ds: VkDescriptorSet,
        k_cache: HostBuffer,
        v_cache: HostBuffer,
        kv_write_ds: VkDescriptorSet,
        gqa_ds: VkDescriptorSet,
        attn_sub_norm_ds: Option<VkDescriptorSet>,
        wo: VkLayerMat,
        post_attn_norm_ds: Option<VkDescriptorSet>,
        ffn_norm_ds: Option<VkDescriptorSet>,
        res_ffn_norm_ds: Option<VkDescriptorSet>,
        ffn: VkLayerFfn,
        post_ffn_norm_ds: Option<VkDescriptorSet>,
        res_next_attn_norm_ds: Option<VkDescriptorSet>,
        is_local_swa: bool,
        skip_rope: bool,
    }

    pub struct VulkanTransformer {
        _lib: DynLib,
        instance: VkInstance,
        device: VkDevice,
        queue: VkQueue,
        desc_layout: VkDescriptorSetLayout,
        desc_pool: VkDescriptorPool,
        pipe_layout: VkPipelineLayout,
        pipe_matvec: VkPipeline,
        pipe_matvec_wide: VkPipeline,
        pipe_matvec_i2: VkPipeline,
        pipe_matvec_batch4: VkPipeline,
        pipe_matvec_i2_batch4: VkPipeline,
        pipe_rmsnorm: VkPipeline,
        pipe_res_add_rmsnorm: VkPipeline,
        pipe_vec_add: VkPipeline,
        pipe_rope: VkPipeline,
        pipe_kv_write: VkPipeline,
        pipe_gqa_attn: VkPipeline,
        pipe_ffn_act: VkPipeline,
        pipe_logit_post: VkPipeline,
        pipe_copy_slice: VkPipeline,
        pipe_moe_router: VkPipeline,
        pipe_moe_act_mul: VkPipeline,
        pipe_moe_exp_matvec: VkPipeline,
        pipe_moe_down_accum: VkPipeline,
        cmd_pool: VkCommandPool,
        cmd_buf: VkCommandBuffer,
        fns: VkFns,
        pub info: VulkanDeviceInfo,
        quant_label: &'static str,
        vram_bytes: usize,
        max_seq: usize,
        has_moe: bool,
        tokens: Vec<u32>,
        // Scratch & persistent GPU buffers (all freed cleanly on Drop)
        buf_x: HostBuffer,
        buf_x_batch: HostBuffer,
        buf_xn: HostBuffer,
        buf_q: HostBuffer,
        buf_k: HostBuffer,
        buf_v: HostBuffer,
        buf_attn: HostBuffer,
        buf_attn_n: HostBuffer,
        buf_proj: HostBuffer,
        buf_gate: HostBuffer,
        buf_up: HostBuffer,
        buf_ff_n: HostBuffer,
        buf_logits: HostBuffer,
        buf_moe_top_idx: HostBuffer,
        buf_moe_top_w: HostBuffer,
        buf_moe_gate: HostBuffer,
        buf_moe_up: HostBuffer,
        buf_moe_sh_proj: HostBuffer,
        param_bufs: Vec<HostBuffer>,
        // Shared operator descriptor sets
        ds_copy_x: VkDescriptorSet,
        ds_copy_x_self: VkDescriptorSet,
        ds_res_proj: VkDescriptorSet,
        ds_res_xn: VkDescriptorSet,
        ds_res_out_norm: VkDescriptorSet,
        ds_ffn_act: VkDescriptorSet,
        ds_moe_act: VkDescriptorSet,
        ds_moe_sh_add: VkDescriptorSet,
        ds_out_norm: VkDescriptorSet,
        ds_logit_post: VkDescriptorSet,
        layers: Vec<VkLayer>,
        lm_head_chunks: Vec<VkLayerMat>,
    }

    impl VulkanTransformer {
        pub fn from_model(
            model: &crate::gguf_model::GgufBitnetModel,
            use_q4: bool,
            max_seq: usize,
        ) -> Result<Self, String> {
            use crate::gguf_model::LayerFfn;
            let mut has_moe = false;
            let mut max_moe_slots = 64usize;
            let mut max_moe_topk = 4usize;
            let mut max_shared_ff = 0usize;
            for l in &model.layers {
                if let LayerFfn::Moe(m) = &l.ffn {
                    if m.n_experts > 256 {
                        return Err(format!("Vulkan Sparse MoE supports up to 256 experts (got {})", m.n_experts));
                    }
                    has_moe = true;
                    let pad = m.d_ff_exp.div_ceil(32) * 32;
                    max_moe_slots = max_moe_slots.max(m.top_k * pad);
                    max_moe_topk = max_moe_topk.max(m.top_k);
                    if let Some(sh) = &m.shared {
                        max_shared_ff = max_shared_ff.max(sh.w_gate.rows());
                    }
                }
            }
            let max_seq = max_seq.clamp(64, 4096);
            unsafe {
                let lib = DynLib::load_vulkan()?;
                let gipa_ptr = lib.sym(b"vkGetInstanceProcAddr\0");
                if gipa_ptr.is_null() {
                    return Err("vkGetInstanceProcAddr not found".into());
                }
                let get_proc: FnGetInstanceProcAddr = std::mem::transmute(gipa_ptr);
                let create_instance = load_vk_fn!(get_proc, ptr::null_mut(), "vkCreateInstance", FnCreateInstance);

                let app_info = VkApplicationInfo {
                    s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                    p_next: ptr::null(),
                    p_application_name: b"bitnet-tryte-llm\0".as_ptr(),
                    application_version: 1,
                    p_engine_name: b"bitnet-tryte-vk\0".as_ptr(),
                    engine_version: 1,
                    api_version: (1 << 22),
                };
                let inst_ci = VkInstanceCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    p_application_info: &app_info,
                    enabled_layer_count: 0,
                    pp_enabled_layer_names: ptr::null(),
                    enabled_extension_count: 0,
                    pp_enabled_extension_names: ptr::null(),
                };
                let mut instance: VkInstance = ptr::null_mut();
                let rc = create_instance(&inst_ci, ptr::null(), &mut instance);
                if rc != VK_SUCCESS || instance.is_null() {
                    return Err(format!("vkCreateInstance failed ({rc})"));
                }

                let destroy_instance = load_vk_fn!(get_proc, instance, "vkDestroyInstance", FnDestroyInstance);
                let enum_phys = load_vk_fn!(get_proc, instance, "vkEnumeratePhysicalDevices", FnEnumPhysDevs);
                let get_phys_props = load_vk_fn!(get_proc, instance, "vkGetPhysicalDeviceProperties", FnGetPhysProps);
                let get_qfam_props = load_vk_fn!(get_proc, instance, "vkGetPhysicalDeviceQueueFamilyProperties", FnGetQueueFamProps);
                let get_mem_props = load_vk_fn!(get_proc, instance, "vkGetPhysicalDeviceMemoryProperties", FnGetMemProps);
                let create_device = load_vk_fn!(get_proc, instance, "vkCreateDevice", FnCreateDevice);

                let mut dev_count = 0u32;
                let _ = enum_phys(instance, &mut dev_count, ptr::null_mut());
                if dev_count == 0 {
                    destroy_instance(instance, ptr::null());
                    return Err("no Vulkan physical devices found".into());
                }
                let mut devs = vec![ptr::null_mut(); dev_count as usize];
                let rc = enum_phys(instance, &mut dev_count, devs.as_mut_ptr());
                if rc != VK_SUCCESS || devs.is_empty() {
                    destroy_instance(instance, ptr::null());
                    return Err(format!("vkEnumeratePhysicalDevices failed ({rc})"));
                }

                let mut chosen: Option<(VkPhysicalDevice, VkPhysicalDeviceProperties, u32, i32)> = None;
                for &pd in &devs {
                    let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
                    get_phys_props(pd, &mut props);
                    let mut qf_cnt = 0u32;
                    get_qfam_props(pd, &mut qf_cnt, ptr::null_mut());
                    if qf_cnt == 0 {
                        continue;
                    }
                    let mut qfs = vec![std::mem::zeroed::<VkQueueFamilyProperties>(); qf_cnt as usize];
                    get_qfam_props(pd, &mut qf_cnt, qfs.as_mut_ptr());
                    if let Some((qidx, _)) = qfs
                        .iter()
                        .enumerate()
                        .find(|(_, q)| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0 && q.queue_count > 0)
                    {
                        let score = match props.device_type {
                            2 => 100,
                            1 => 80,
                            3 => 40,
                            4 => 10,
                            _ => 5,
                        };
                        if chosen.as_ref().map_or(true, |c| score > c.3) {
                            chosen = Some((pd, props, qidx as u32, score));
                        }
                    }
                }
                let (phys_dev, props, qfam_idx, _) = match chosen {
                    Some(c) => c,
                    None => {
                        destroy_instance(instance, ptr::null());
                        return Err("no Vulkan compute queue family found".into());
                    }
                };
                let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
                get_mem_props(phys_dev, &mut mem_props);

                let prio = 1.0f32;
                let qci = VkDeviceQueueCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    queue_family_index: qfam_idx,
                    queue_count: 1,
                    p_queue_priorities: &prio,
                };
                let dci = VkDeviceCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    queue_create_info_count: 1,
                    p_queue_create_infos: &qci,
                    enabled_layer_count: 0,
                    pp_enabled_layer_names: ptr::null(),
                    enabled_extension_count: 0,
                    pp_enabled_extension_names: ptr::null(),
                    p_enabled_features: ptr::null(),
                };
                let mut device: VkDevice = ptr::null_mut();
                let rc = create_device(phys_dev, &dci, ptr::null(), &mut device);
                if rc != VK_SUCCESS || device.is_null() {
                    destroy_instance(instance, ptr::null());
                    return Err(format!("vkCreateDevice failed ({rc})"));
                }

                let destroy_device = load_vk_fn!(get_proc, instance, "vkDestroyDevice", FnDestroyDevice);
                let get_device_queue = load_vk_fn!(get_proc, instance, "vkGetDeviceQueue", FnGetDeviceQueue);
                let create_buffer = load_vk_fn!(get_proc, instance, "vkCreateBuffer", FnCreateBuffer);
                let destroy_buffer = load_vk_fn!(get_proc, instance, "vkDestroyBuffer", FnDestroyBuffer);
                let get_buf_mem_reqs = load_vk_fn!(get_proc, instance, "vkGetBufferMemoryRequirements", FnGetBufMemReqs);
                let alloc_mem = load_vk_fn!(get_proc, instance, "vkAllocateMemory", FnAllocMem);
                let free_mem = load_vk_fn!(get_proc, instance, "vkFreeMemory", FnFreeMem);
                let bind_buf_mem = load_vk_fn!(get_proc, instance, "vkBindBufferMemory", FnBindBufMem);
                let map_mem = load_vk_fn!(get_proc, instance, "vkMapMemory", FnMapMem);
                let unmap_mem = load_vk_fn!(get_proc, instance, "vkUnmapMemory", FnUnmapMem);
                let create_desc_set_layout = load_vk_fn!(get_proc, instance, "vkCreateDescriptorSetLayout", FnCreateDescSetLayout);
                let destroy_desc_set_layout = load_vk_fn!(get_proc, instance, "vkDestroyDescriptorSetLayout", FnDestroyDescSetLayout);
                let create_desc_pool = load_vk_fn!(get_proc, instance, "vkCreateDescriptorPool", FnCreateDescPool);
                let destroy_desc_pool = load_vk_fn!(get_proc, instance, "vkDestroyDescriptorPool", FnDestroyDescPool);
                let alloc_desc_sets = load_vk_fn!(get_proc, instance, "vkAllocateDescriptorSets", FnAllocDescSets);
                let update_desc_sets = load_vk_fn!(get_proc, instance, "vkUpdateDescriptorSets", FnUpdateDescSets);
                let create_pipe_layout = load_vk_fn!(get_proc, instance, "vkCreatePipelineLayout", FnCreatePipeLayout);
                let destroy_pipe_layout = load_vk_fn!(get_proc, instance, "vkDestroyPipelineLayout", FnDestroyPipeLayout);
                let create_shader_mod = load_vk_fn!(get_proc, instance, "vkCreateShaderModule", FnCreateShaderMod);
                let destroy_shader_mod = load_vk_fn!(get_proc, instance, "vkDestroyShaderModule", FnDestroyShaderMod);
                let create_compute_pipes = load_vk_fn!(get_proc, instance, "vkCreateComputePipelines", FnCreateComputePipes);
                let destroy_pipe = load_vk_fn!(get_proc, instance, "vkDestroyPipeline", FnDestroyPipe);
                let create_cmd_pool = load_vk_fn!(get_proc, instance, "vkCreateCommandPool", FnCreateCmdPool);
                let destroy_cmd_pool = load_vk_fn!(get_proc, instance, "vkDestroyCommandPool", FnDestroyCmdPool);
                let alloc_cmd_bufs = load_vk_fn!(get_proc, instance, "vkAllocateCommandBuffers", FnAllocCmdBufs);
                let begin_cmd_buf = load_vk_fn!(get_proc, instance, "vkBeginCommandBuffer", FnBeginCmdBuf);
                let end_cmd_buf = load_vk_fn!(get_proc, instance, "vkEndCommandBuffer", FnEndCmdBuf);
                let cmd_bind_pipe = load_vk_fn!(get_proc, instance, "vkCmdBindPipeline", FnCmdBindPipe);
                let cmd_bind_desc_sets = load_vk_fn!(get_proc, instance, "vkCmdBindDescriptorSets", FnCmdBindDescSets);
                let cmd_push_consts = load_vk_fn!(get_proc, instance, "vkCmdPushConstants", FnCmdPushConsts);
                let cmd_dispatch = load_vk_fn!(get_proc, instance, "vkCmdDispatch", FnCmdDispatch);
                let cmd_pipeline_barrier = load_vk_fn!(get_proc, instance, "vkCmdPipelineBarrier", FnCmdPipelineBarrier);
                let queue_submit = load_vk_fn!(get_proc, instance, "vkQueueSubmit", FnQueueSubmit);
                let queue_wait_idle = load_vk_fn!(get_proc, instance, "vkQueueWaitIdle", FnQueueWaitIdle);

                let mut queue: VkQueue = ptr::null_mut();
                get_device_queue(device, qfam_idx, 0, &mut queue);

                let bindings = [0u32, 1, 2, 3, 4].map(|binding| VkDescriptorSetLayoutBinding {
                    binding,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    p_immutable_samplers: ptr::null(),
                });
                let dsl_ci = VkDescriptorSetLayoutCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    binding_count: 5,
                    p_bindings: bindings.as_ptr(),
                };
                let mut desc_layout: VkDescriptorSetLayout = 0;
                let rc = create_desc_set_layout(device, &dsl_ci, ptr::null(), &mut desc_layout);
                if rc != VK_SUCCESS {
                    return Err(format!("vkCreateDescriptorSetLayout failed ({rc})"));
                }

                let pc_range = VkPushConstantRange {
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    offset: 0,
                    size: VK_PC_BYTES,
                };
                let pl_ci = VkPipelineLayoutCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    set_layout_count: 1,
                    p_set_layouts: &desc_layout,
                    push_constant_range_count: 1,
                    p_push_constant_ranges: &pc_range,
                };
                let mut pipe_layout: VkPipelineLayout = 0;
                let rc = create_pipe_layout(device, &pl_ci, ptr::null(), &mut pipe_layout);
                if rc != VK_SUCCESS {
                    return Err(format!("vkCreatePipelineLayout failed ({rc})"));
                }

                let build_pipe = |spv: Vec<u32>, label: &str| -> Result<VkPipeline, String> {
                    let sm_ci = VkShaderModuleCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        code_size: spv.len() * 4,
                        p_code: spv.as_ptr(),
                    };
                    let mut sm: VkShaderModule = 0;
                    let rc = create_shader_mod(device, &sm_ci, ptr::null(), &mut sm);
                    if rc != VK_SUCCESS {
                        return Err(format!("vkCreateShaderModule({label}) failed ({rc})"));
                    }
                    let cp_ci = VkComputePipelineCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        stage: VkPipelineShaderStageCreateInfo {
                            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                            p_next: ptr::null(),
                            flags: 0,
                            stage: VK_SHADER_STAGE_COMPUTE_BIT,
                            module: sm,
                            p_name: b"main\0".as_ptr(),
                            p_specialization_info: ptr::null(),
                        },
                        layout: pipe_layout,
                        base_pipeline_handle: 0,
                        base_pipeline_index: -1,
                    };
                    let mut pipe: VkPipeline = 0;
                    let rc = create_compute_pipes(device, 0, 1, &cp_ci, ptr::null(), &mut pipe);
                    destroy_shader_mod(device, sm, ptr::null());
                    if rc != VK_SUCCESS {
                        return Err(format!("vkCreateComputePipelines({label}) failed ({rc})"));
                    }
                    Ok(pipe)
                };

                let pipe_matvec = build_pipe(emit_matvec_spirv_cfg(if use_q4 { 0 } else { 1 }, true), "matvec")?;
                let pipe_matvec_wide = build_pipe(emit_matvec_spirv_cfg(if use_q4 { 0 } else { 1 }, false), "matvec_wide")?;
                let pipe_matvec_i2 = build_pipe(emit_matvec_spirv_cfg(2, true), "matvec_i2")?;
                let pipe_matvec_batch4 = build_pipe(emit_matvec_batch4_spirv(if use_q4 { 0 } else { 1 }), "matvec_b4")?;
                let pipe_matvec_i2_batch4 = build_pipe(emit_matvec_batch4_spirv(2), "matvec_i2_b4")?;
                let pipe_rmsnorm = build_pipe(emit_rmsnorm_spirv(), "rmsnorm")?;
                let pipe_res_add_rmsnorm = build_pipe(emit_res_add_rmsnorm_spirv(), "res_add_rmsnorm")?;
                let pipe_vec_add = build_pipe(emit_vec_add_spirv(), "vec_add")?;
                let pipe_rope = build_pipe(emit_rope_spirv(), "rope")?;
                let pipe_kv_write = build_pipe(emit_kv_write_spirv(), "kv_write")?;
                let pipe_gqa_attn = build_pipe(emit_gqa_attn_spirv(), "gqa_attn")?;
                let pipe_ffn_act = build_pipe(emit_ffn_act_mul_spirv(), "ffn_act")?;
                let pipe_logit_post = build_pipe(emit_logit_post_spirv(), "logit_post")?;
                let pipe_copy_slice = build_pipe(emit_copy_slice_spirv(), "copy_slice")?;
                let pipe_moe_router = build_pipe(emit_moe_router_topk_spirv(), "moe_router")?;
                let pipe_moe_act_mul = build_pipe(emit_moe_act_mul_spirv(), "moe_act_mul")?;
                let pipe_moe_exp_matvec = build_pipe(emit_moe_matvec_spirv(use_q4, false), "moe_exp_matvec")?;
                let pipe_moe_down_accum = build_pipe(emit_moe_matvec_spirv(use_q4, true), "moe_down_accum")?;

                let n_layers = model.layers.len();
                let max_sets = (n_layers * 38 + 64) as u32;
                let pool_sz = VkDescriptorPoolSize {
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: max_sets * 5,
                };
                let dp_ci = VkDescriptorPoolCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    max_sets,
                    pool_size_count: 1,
                    p_pool_sizes: &pool_sz,
                };
                let mut desc_pool: VkDescriptorPool = 0;
                let rc = create_desc_pool(device, &dp_ci, ptr::null(), &mut desc_pool);
                if rc != VK_SUCCESS {
                    return Err(format!("vkCreateDescriptorPool failed ({rc})"));
                }

                let cp_ci = VkCommandPoolCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                    queue_family_index: qfam_idx,
                };
                let mut cmd_pool: VkCommandPool = 0;
                let rc = create_cmd_pool(device, &cp_ci, ptr::null(), &mut cmd_pool);
                if rc != VK_SUCCESS {
                    return Err(format!("vkCreateCommandPool failed ({rc})"));
                }
                let cb_ai = VkCommandBufferAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    command_pool: cmd_pool,
                    level: 0,
                    command_buffer_count: 1,
                };
                let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
                let rc = alloc_cmd_bufs(device, &cb_ai, &mut cmd_buf);
                if rc != VK_SUCCESS {
                    return Err(format!("vkAllocateCommandBuffers failed ({rc})"));
                }

                let fns = VkFns {
                    destroy_instance,
                    destroy_device,
                    create_buffer,
                    destroy_buffer,
                    get_buf_mem_reqs,
                    alloc_mem,
                    free_mem,
                    bind_buf_mem,
                    map_mem,
                    unmap_mem,
                    destroy_desc_set_layout,
                    destroy_desc_pool,
                    alloc_desc_sets,
                    update_desc_sets,
                    destroy_pipe_layout,
                    destroy_pipe,
                    destroy_cmd_pool,
                    begin_cmd_buf,
                    end_cmd_buf,
                    cmd_bind_pipe,
                    cmd_bind_desc_sets,
                    cmd_push_consts,
                    cmd_dispatch,
                    cmd_pipeline_barrier,
                    queue_submit,
                    queue_wait_idle,
                };

                let mut vram_bytes = 0usize;
                let alloc_zeroed_f32 = |elems: usize, vram: &mut usize| -> Result<HostBuffer, String> {
                    let padded = elems.div_ceil(32) * 32;
                    let bytes = (padded.max(64) * 4) as u64;
                    let hb = VulkanComputeContext::alloc_host_buf_raw(device, &mem_props, &fns, bytes)?;
                    ptr::write_bytes(hb.mapped, 0, hb.size as usize);
                    *vram += hb.size as usize;
                    Ok(hb)
                };

                let cfg = &model.cfg;
                let kv_dim = cfg.n_kv_heads * cfg.head_dim;
                const PREFILL_CHUNK: usize = 64;
                const VK_BATCH: usize = 4;
                let buf_x = alloc_zeroed_f32(cfg.d_model * VK_BATCH, &mut vram_bytes)?;
                let buf_x_batch = alloc_zeroed_f32(cfg.d_model * PREFILL_CHUNK, &mut vram_bytes)?;
                let buf_xn = alloc_zeroed_f32(cfg.d_model * VK_BATCH, &mut vram_bytes)?;
                let buf_q = alloc_zeroed_f32(cfg.q_dim * VK_BATCH, &mut vram_bytes)?;
                let buf_k = alloc_zeroed_f32(kv_dim * VK_BATCH, &mut vram_bytes)?;
                let buf_v = alloc_zeroed_f32(kv_dim * VK_BATCH, &mut vram_bytes)?;
                let buf_attn = alloc_zeroed_f32(cfg.q_dim * VK_BATCH, &mut vram_bytes)?;
                let buf_attn_n = alloc_zeroed_f32(cfg.q_dim * VK_BATCH, &mut vram_bytes)?;
                let buf_proj = alloc_zeroed_f32(cfg.d_model * VK_BATCH, &mut vram_bytes)?;
                let dense_ff_cap = cfg.d_ff.max(max_shared_ff).max(64);
                let buf_gate = alloc_zeroed_f32(dense_ff_cap * VK_BATCH, &mut vram_bytes)?;
                let buf_up = alloc_zeroed_f32(dense_ff_cap * VK_BATCH, &mut vram_bytes)?;
                let buf_ff_n = alloc_zeroed_f32(dense_ff_cap * VK_BATCH, &mut vram_bytes)?;
                // `buf_logits` MUST prefer HOST_CACHED memory so CPU readback of 49k..262k logits is ~0.08 ms instead of 35 ms!
                let logits_bytes = (cfg.vocab_size.div_ceil(32) * 32).max(64) as u64 * 4;
                let buf_logits = VulkanComputeContext::alloc_cached_host_buf_raw(device, &mem_props, &fns, logits_bytes)?;
                ptr::write_bytes(buf_logits.mapped, 0, buf_logits.size as usize);
                vram_bytes += buf_logits.size as usize;

                let buf_moe_top_idx = alloc_zeroed_f32(max_moe_topk, &mut vram_bytes)?;
                let buf_moe_top_w = alloc_zeroed_f32(max_moe_topk, &mut vram_bytes)?;
                let buf_moe_gate = alloc_zeroed_f32(max_moe_slots, &mut vram_bytes)?;
                let buf_moe_up = alloc_zeroed_f32(max_moe_slots, &mut vram_bytes)?;
                let buf_moe_sh_proj = alloc_zeroed_f32(if has_moe { cfg.d_model } else { 64 }, &mut vram_bytes)?;

                let bind_5 = |b0: &HostBuffer,
                                  b1: &HostBuffer,
                                  b2: &HostBuffer,
                                  b3: &HostBuffer,
                                  b4: &HostBuffer|
                 -> Result<VkDescriptorSet, String> {
                    let ds_ai = VkDescriptorSetAllocateInfo {
                        s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                        p_next: ptr::null(),
                        descriptor_pool: desc_pool,
                        descriptor_set_count: 1,
                        p_set_layouts: &desc_layout,
                    };
                    let mut ds: VkDescriptorSet = 0;
                    let rc = (fns.alloc_desc_sets)(device, &ds_ai, &mut ds);
                    if rc != VK_SUCCESS {
                        return Err(format!("vkAllocateDescriptorSets failed ({rc})"));
                    }
                    let infos = [
                        VkDescriptorBufferInfo { buffer: b0.buf, offset: 0, range: b0.size },
                        VkDescriptorBufferInfo { buffer: b1.buf, offset: 0, range: b1.size },
                        VkDescriptorBufferInfo { buffer: b2.buf, offset: 0, range: b2.size },
                        VkDescriptorBufferInfo { buffer: b3.buf, offset: 0, range: b3.size },
                        VkDescriptorBufferInfo { buffer: b4.buf, offset: 0, range: b4.size },
                    ];
                    let writes = [0u32, 1, 2, 3, 4].map(|bi| VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: ptr::null(),
                        dst_set: ds,
                        dst_binding: bi,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: ptr::null(),
                        p_buffer_info: &infos[bi as usize],
                        p_texel_buffer_view: ptr::null(),
                    });
                    (fns.update_desc_sets)(device, 5, writes.as_ptr(), 0, ptr::null());
                    Ok(ds)
                };
                let bind_4 = |b0: &HostBuffer, b1: &HostBuffer, b2: &HostBuffer, b3: &HostBuffer| -> Result<VkDescriptorSet, String> {
                    bind_5(b0, b1, b2, b3, b0)
                };

                let mut param_bufs: Vec<HostBuffer> = Vec::new();
                let upload_f32 = |data: &[f32], pbufs: &mut Vec<HostBuffer>, vram: &mut usize| -> Result<usize, String> {
                    let bytes = (data.len().max(4) * 4) as u64;
                    let hb = VulkanComputeContext::alloc_host_buf_raw(device, &mem_props, &fns, bytes)?;
                    if !data.is_empty() {
                        ptr::copy_nonoverlapping(data.as_ptr() as *const u8, hb.mapped, data.len() * 4);
                    }
                    *vram += hb.size as usize;
                    let idx = pbufs.len();
                    pbufs.push(hb);
                    Ok(idx)
                };

                // Upload RoPE inv_freqs (global & optional local SWA)
                let rope_global_idx = upload_f32(model.rope.inv_freqs(), &mut param_bufs, &mut vram_bytes)?;
                let rope_local_idx = if let Some(rl) = &model.rope_local {
                    upload_f32(rl.inv_freqs(), &mut param_bufs, &mut vram_bytes)?
                } else {
                    rope_global_idx
                };
                let out_norm_idx = upload_f32(&model.output_norm, &mut param_bufs, &mut vram_bytes)?;

                let ds_copy_x = bind_4(&buf_x_batch, &buf_x, &buf_x, &buf_x)?;
                let ds_copy_x_self = bind_4(&buf_x, &buf_x, &buf_x, &buf_x)?;
                let ds_res_proj = bind_4(&buf_x, &buf_proj, &buf_x, &buf_x)?;
                let ds_res_xn = bind_4(&buf_x, &buf_xn, &buf_x, &buf_x)?;
                let ds_res_out_norm = bind_4(&buf_x, &buf_proj, &param_bufs[out_norm_idx], &buf_xn)?;
                let ds_ffn_act = bind_4(&buf_gate, &buf_up, &buf_gate, &buf_gate)?;
                let ds_moe_act = bind_4(&buf_moe_gate, &buf_moe_up, &buf_moe_top_w, &buf_moe_gate)?;
                let ds_moe_sh_add = bind_4(&buf_proj, &buf_moe_sh_proj, &buf_proj, &buf_proj)?;
                let ds_out_norm = bind_4(&buf_x, &param_bufs[out_norm_idx], &buf_xn, &buf_x)?;
                let ds_logit_post = bind_4(&buf_logits, &buf_logits, &buf_logits, &buf_logits)?;

                let mut tmp_q8_qs: Vec<u32> = Vec::new();
                let mut tmp_q8_sc: Vec<f32> = Vec::new();
                let mut tmp_q4_qs: Vec<u32> = Vec::new();
                let mut tmp_q4_sc: Vec<f32> = Vec::new();

                let upload_raw_mat = |rows: usize,
                                          cols_pad: usize,
                                          qs_sl: &[u32],
                                          sc_sl: &[f32],
                                          in_buf: &HostBuffer,
                                          out_buf: &HostBuffer,
                                          y_off: u32,
                                          is_i2: bool,
                                          vram: &mut usize|
                 -> Result<VkLayerMat, String> {
                    let qs_bytes = (qs_sl.len() * 4) as u64;
                    let sc_bytes = (sc_sl.len() * 4) as u64;
                    let qs_buf = VulkanComputeContext::alloc_host_buf_raw(device, &mem_props, &fns, qs_bytes)?;
                    let sc_buf = VulkanComputeContext::alloc_host_buf_raw(device, &mem_props, &fns, sc_bytes)?;
                    ptr::copy_nonoverlapping(qs_sl.as_ptr() as *const u8, qs_buf.mapped, qs_bytes as usize);
                    ptr::copy_nonoverlapping(sc_sl.as_ptr() as *const u8, sc_buf.mapped, sc_bytes as usize);
                    *vram += (qs_buf.size + sc_buf.size) as usize;
                    let desc_set = bind_4(&qs_buf, &sc_buf, in_buf, out_buf)?;
                    Ok(VkLayerMat {
                        qs: qs_buf,
                        scales: sc_buf,
                        desc_set,
                        rows: rows as u32,
                        cols_pad: cols_pad as u32,
                        bpr: (cols_pad / 32) as u32,
                        y_off,
                        is_i2,
                    })
                };

                let mut upload_q8_mat = |rows: usize,
                                         cols_pad: usize,
                                         q8_qs: &[u32],
                                         q8_sc: &[f32],
                                         in_buf: &HostBuffer,
                                         out_buf: &HostBuffer,
                                         y_off: u32,
                                         vram: &mut usize|
                 -> Result<VkLayerMat, String> {
                    let (qs_sl, sc_sl): (&[u32], &[f32]) = if use_q4 {
                        crate::tmac::convert_q8_32_to_q4_32(q8_qs, q8_sc, &mut tmp_q4_qs, &mut tmp_q4_sc);
                        (&tmp_q4_qs, &tmp_q4_sc)
                    } else {
                        (q8_qs, q8_sc)
                    };
                    upload_raw_mat(rows, cols_pad, qs_sl, sc_sl, in_buf, out_buf, y_off, false, vram)
                };

                let mut has_native_i2 = false;
                let mut upload_linear = |layer: &crate::tmac::LinearLayer,
                                         in_buf: &HostBuffer,
                                         out_buf: &HostBuffer,
                                         vram: &mut usize|
                 -> Result<VkLayerMat, String> {
                    if let Some((r, cols_pad)) = layer.export_i2_256(&mut tmp_q8_qs, &mut tmp_q8_sc) {
                        has_native_i2 = true;
                        upload_raw_mat(r, cols_pad, &tmp_q8_qs, &tmp_q8_sc, in_buf, out_buf, 0, true, vram)
                    } else {
                        let (r, cols_pad) = layer.export_q8_32_range(0, layer.rows(), &mut tmp_q8_qs, &mut tmp_q8_sc);
                        upload_q8_mat(r, cols_pad, &tmp_q8_qs, &tmp_q8_sc, in_buf, out_buf, 0, vram)
                    }
                };

                let upload_packed_experts = |exps: &[crate::tmac::LinearLayer],
                                             in_buf: &HostBuffer,
                                             out_buf: &HostBuffer,
                                             vram: &mut usize|
                 -> Result<VkLayerMat, String> {
                    let mut all_qs: Vec<u32> = Vec::new();
                    let mut all_sc: Vec<f32> = Vec::new();
                    let mut exp_q8_qs: Vec<u32> = Vec::new();
                    let mut exp_q8_sc: Vec<f32> = Vec::new();
                    let mut exp_q4_qs: Vec<u32> = Vec::new();
                    let mut exp_q4_sc: Vec<f32> = Vec::new();
                    let mut rows_per_exp = 0usize;
                    let mut cols_pad = 0usize;
                    for e in exps {
                        let (r, cp) = e.export_q8_32_range(0, e.rows(), &mut exp_q8_qs, &mut exp_q8_sc);
                        rows_per_exp = r;
                        cols_pad = cp;
                        if use_q4 {
                            crate::tmac::convert_q8_32_to_q4_32(&exp_q8_qs, &exp_q8_sc, &mut exp_q4_qs, &mut exp_q4_sc);
                            all_qs.extend_from_slice(&exp_q4_qs);
                            all_sc.extend_from_slice(&exp_q4_sc);
                        } else {
                            all_qs.extend_from_slice(&exp_q8_qs);
                            all_sc.extend_from_slice(&exp_q8_sc);
                        }
                    }
                    let qs_bytes = (all_qs.len() * 4) as u64;
                    let sc_bytes = (all_sc.len() * 4) as u64;
                    let qs_buf = VulkanComputeContext::alloc_host_buf_raw(device, &mem_props, &fns, qs_bytes)?;
                    let sc_buf = VulkanComputeContext::alloc_host_buf_raw(device, &mem_props, &fns, sc_bytes)?;
                    ptr::copy_nonoverlapping(all_qs.as_ptr() as *const u8, qs_buf.mapped, qs_bytes as usize);
                    ptr::copy_nonoverlapping(all_sc.as_ptr() as *const u8, sc_buf.mapped, sc_bytes as usize);
                    *vram += (qs_buf.size + sc_buf.size) as usize;
                    let desc_set = bind_5(&qs_buf, &sc_buf, in_buf, out_buf, &buf_moe_top_idx)?;
                    Ok(VkLayerMat {
                        qs: qs_buf,
                        scales: sc_buf,
                        desc_set,
                        rows: rows_per_exp as u32,
                        cols_pad: cols_pad as u32,
                        bpr: (cols_pad / 32) as u32,
                        y_off: 0,
                        is_i2: false,
                    })
                };

                let mut layers = Vec::with_capacity(n_layers);
                let mut attn_norm_param_idxs: Vec<Option<usize>> = Vec::with_capacity(n_layers);
                for blk in &model.layers {
                    let (attn_norm_ds, attn_norm_idx) = if let Some(w) = &blk.attn_norm {
                        let wi = upload_f32(w, &mut param_bufs, &mut vram_bytes)?;
                        (Some(bind_4(&buf_x, &param_bufs[wi], &buf_xn, &buf_x)?), Some(wi))
                    } else {
                        (None, None)
                    };
                    attn_norm_param_idxs.push(attn_norm_idx);
                    let attn_in = if attn_norm_ds.is_some() { &buf_xn } else { &buf_x };

                    let wq = upload_linear(&blk.wq, attn_in, &buf_q, &mut vram_bytes)?;
                    let wk = upload_linear(&blk.wk, attn_in, &buf_k, &mut vram_bytes)?;
                    let wv = upload_linear(&blk.wv, attn_in, &buf_v, &mut vram_bytes)?;

                    let q_bias_ds = if let Some(b) = &blk.q_bias {
                        let bi = upload_f32(b, &mut param_bufs, &mut vram_bytes)?;
                        Some(bind_4(&buf_q, &param_bufs[bi], &buf_q, &buf_q)?)
                    } else {
                        None
                    };
                    let k_bias_ds = if let Some(b) = &blk.k_bias {
                        let bi = upload_f32(b, &mut param_bufs, &mut vram_bytes)?;
                        Some(bind_4(&buf_k, &param_bufs[bi], &buf_k, &buf_k)?)
                    } else {
                        None
                    };
                    let v_bias_ds = if let Some(b) = &blk.v_bias {
                        let bi = upload_f32(b, &mut param_bufs, &mut vram_bytes)?;
                        Some(bind_4(&buf_v, &param_bufs[bi], &buf_v, &buf_v)?)
                    } else {
                        None
                    };

                    let q_norm_ds = if let Some(qn) = &blk.attn_q_norm {
                        let qi = upload_f32(qn, &mut param_bufs, &mut vram_bytes)?;
                        let (nh, hd) = if qn.len() == cfg.n_heads * cfg.head_dim && cfg.n_heads > 1 {
                            (1u32, qn.len() as u32)
                        } else {
                            (cfg.n_heads as u32, cfg.head_dim as u32)
                        };
                        Some((bind_4(&buf_q, &param_bufs[qi], &buf_q, &buf_q)?, nh, hd))
                    } else {
                        None
                    };
                    let k_norm_ds = if let Some(kn) = &blk.attn_k_norm {
                        let ki = upload_f32(kn, &mut param_bufs, &mut vram_bytes)?;
                        let (nh, hd) = if kn.len() == cfg.n_kv_heads * cfg.head_dim && cfg.n_kv_heads > 1 {
                            (1u32, kn.len() as u32)
                        } else {
                            (cfg.n_kv_heads as u32, cfg.head_dim as u32)
                        };
                        Some((bind_4(&buf_k, &param_bufs[ki], &buf_k, &buf_k)?, nh, hd))
                    } else {
                        None
                    };

                    let r_idx = if blk.is_local_swa { rope_local_idx } else { rope_global_idx };
                    let rope_q_ds = bind_4(&buf_q, &param_bufs[r_idx], &buf_q, &buf_q)?;
                    let rope_k_ds = bind_4(&buf_k, &param_bufs[r_idx], &buf_k, &buf_k)?;

                    let kv_elems = max_seq * kv_dim;
                    let k_cache = alloc_zeroed_f32(kv_elems, &mut vram_bytes)?;
                    let v_cache = alloc_zeroed_f32(kv_elems, &mut vram_bytes)?;
                    let kv_write_ds = bind_4(&buf_k, &buf_v, &k_cache, &v_cache)?;
                    let gqa_ds = bind_4(&buf_q, &k_cache, &v_cache, &buf_attn)?;

                    let attn_sub_norm_ds = if let Some(sub) = &blk.attn_sub_norm {
                        let si = upload_f32(sub, &mut param_bufs, &mut vram_bytes)?;
                        Some(bind_4(&buf_attn, &param_bufs[si], &buf_attn_n, &buf_attn)?)
                    } else {
                        None
                    };
                    let wo_in = if attn_sub_norm_ds.is_some() { &buf_attn_n } else { &buf_attn };
                    let wo = upload_linear(&blk.wo, wo_in, &buf_proj, &mut vram_bytes)?;

                    let post_attn_norm_ds = if let Some(pn) = &blk.post_attn_norm {
                        let pi = upload_f32(pn, &mut param_bufs, &mut vram_bytes)?;
                        Some(bind_4(&buf_proj, &param_bufs[pi], &buf_xn, &buf_proj)?)
                    } else {
                        None
                    };
                    let (ffn_norm_ds, res_ffn_norm_ds) = if let Some(fnm) = &blk.ffn_norm {
                        let fi = upload_f32(fnm, &mut param_bufs, &mut vram_bytes)?;
                        let fds = bind_4(&buf_x, &param_bufs[fi], &buf_xn, &buf_x)?;
                        let rfds = if post_attn_norm_ds.is_none() {
                            Some(bind_4(&buf_x, &buf_proj, &param_bufs[fi], &buf_xn)?)
                        } else {
                            None
                        };
                        (Some(fds), rfds)
                    } else {
                        (None, None)
                    };
                    let ffn_in = if ffn_norm_ds.is_some() { &buf_xn } else { &buf_x };

                    let ffn = match &blk.ffn {
                        LayerFfn::Dense(df) => {
                            let w_gate = upload_linear(&df.w_gate, ffn_in, &buf_gate, &mut vram_bytes)?;
                            let w_up = upload_linear(&df.w_up, ffn_in, &buf_up, &mut vram_bytes)?;
                            let ffn_sub_norm_ds = if let Some(sub) = &blk.ffn_sub_norm {
                                let si = upload_f32(sub, &mut param_bufs, &mut vram_bytes)?;
                                Some(bind_4(&buf_gate, &param_bufs[si], &buf_ff_n, &buf_gate)?)
                            } else {
                                None
                            };
                            let down_in = if ffn_sub_norm_ds.is_some() { &buf_ff_n } else { &buf_gate };
                            let w_down = upload_linear(&df.w_down, down_in, &buf_proj, &mut vram_bytes)?;
                            VkLayerFfn::Dense(VkDenseFfn { w_gate, w_up, ffn_sub_norm_ds, w_down })
                        }
                        LayerFfn::Moe(moe) => {
                            let ri = upload_f32(&moe.router, &mut param_bufs, &mut vram_bytes)?;
                            let router_ds = bind_4(ffn_in, &param_bufs[ri], &buf_moe_top_idx, &buf_moe_top_w)?;
                            let gate_all = upload_packed_experts(&moe.gate_exps, ffn_in, &buf_moe_gate, &mut vram_bytes)?;
                            let up_all = upload_packed_experts(&moe.up_exps, ffn_in, &buf_moe_up, &mut vram_bytes)?;
                            let down_all = upload_packed_experts(&moe.down_exps, &buf_moe_gate, &buf_proj, &mut vram_bytes)?;
                            let shared = if let Some(sh) = &moe.shared {
                                let wg = upload_linear(&sh.w_gate, ffn_in, &buf_gate, &mut vram_bytes)?;
                                let wu = upload_linear(&sh.w_up, ffn_in, &buf_up, &mut vram_bytes)?;
                                let wd = upload_linear(&sh.w_down, &buf_gate, &buf_moe_sh_proj, &mut vram_bytes)?;
                                Some(Box::new(VkDenseFfn {
                                    w_gate: wg,
                                    w_up: wu,
                                    ffn_sub_norm_ds: None,
                                    w_down: wd,
                                }))
                            } else {
                                None
                            };
                            VkLayerFfn::Moe(VkMoeFfn {
                                n_experts: moe.n_experts as u32,
                                top_k: moe.top_k as u32,
                                d_ff_exp: moe.d_ff_exp as u32,
                                d_ff_exp_pad: (moe.d_ff_exp.div_ceil(32) * 32) as u32,
                                norm_weights: if moe.norm_weights { 1 } else { 0 },
                                weights_scale_u: moe.weights_scale.to_bits(),
                                router_ds,
                                gate_all,
                                up_all,
                                down_all,
                                shared,
                            })
                        }
                    };

                    let post_ffn_norm_ds = if let Some(pn) = &blk.post_ffn_norm {
                        let pi = upload_f32(pn, &mut param_bufs, &mut vram_bytes)?;
                        Some(bind_4(&buf_proj, &param_bufs[pi], &buf_xn, &buf_proj)?)
                    } else {
                        None
                    };

                    layers.push(VkLayer {
                        attn_norm_ds,
                        wq,
                        wk,
                        wv,
                        q_bias_ds,
                        k_bias_ds,
                        v_bias_ds,
                        q_norm_ds,
                        k_norm_ds,
                        rope_q_ds,
                        rope_k_ds,
                        k_cache,
                        v_cache,
                        kv_write_ds,
                        gqa_ds,
                        attn_sub_norm_ds,
                        wo,
                        post_attn_norm_ds,
                        ffn_norm_ds,
                        res_ffn_norm_ds,
                        ffn,
                        post_ffn_norm_ds,
                        res_next_attn_norm_ds: None,
                        is_local_swa: blk.is_local_swa,
                        skip_rope: blk.skip_rope,
                    });
                }
                for li in 0..n_layers.saturating_sub(1) {
                    if layers[li].post_ffn_norm_ds.is_none() {
                        if let Some(next_wi) = attn_norm_param_idxs[li + 1] {
                            layers[li].res_next_attn_norm_ds = Some(bind_4(
                                &buf_x,
                                &buf_proj,
                                &param_bufs[next_wi],
                                &buf_xn,
                            )?);
                        }
                    }
                }

                // Upload chunked LM-head (<= 65,536 rows per buffer so every allocation stays well under 128 MB)
                const LM_CHUNK_ROWS: usize = 65_536;
                let mut lm_head_chunks = Vec::new();
                let mut r0 = 0usize;
                while r0 < cfg.vocab_size {
                    let r1 = (r0 + LM_CHUNK_ROWS).min(cfg.vocab_size);
                    let (rows, cols_pad) = if let Some(head) = &model.lm_head {
                        head.export_q8_32_range(r0, r1, &mut tmp_q8_qs, &mut tmp_q8_sc)
                    } else {
                        model.token_embd.export_q8_32_range(
                            cfg.vocab_size,
                            cfg.d_model,
                            r0,
                            r1,
                            &mut tmp_q8_qs,
                            &mut tmp_q8_sc,
                        )
                    };
                    let mat = upload_q8_mat(
                        rows,
                        cols_pad,
                        &tmp_q8_qs,
                        &tmp_q8_sc,
                        &buf_xn,
                        &buf_logits,
                        r0 as u32,
                        &mut vram_bytes,
                    )?;
                    lm_head_chunks.push(mat);
                    r0 = r1;
                }

                let api_maj = props.api_version >> 22;
                let api_min = (props.api_version >> 12) & 0x3FF;
                let api_pat = props.api_version & 0xFFF;
                let info = VulkanDeviceInfo {
                    name: cstr_to_string(&props.device_name),
                    api_version: format!("{api_maj}.{api_min}.{api_pat}"),
                    device_type: device_type_name(props.device_type).to_string(),
                    compute_queue_family: qfam_idx,
                };

                Ok(Self {
                    _lib: lib,
                    instance,
                    device,
                    queue,
                    desc_layout,
                    desc_pool,
                    pipe_layout,
                    pipe_matvec,
                    pipe_matvec_wide,
                    pipe_matvec_i2,
                    pipe_matvec_batch4,
                    pipe_matvec_i2_batch4,
                    pipe_rmsnorm,
                    pipe_res_add_rmsnorm,
                    pipe_vec_add,
                    pipe_rope,
                    pipe_kv_write,
                    pipe_gqa_attn,
                    pipe_ffn_act,
                    pipe_logit_post,
                    pipe_copy_slice,
                    pipe_moe_router,
                    pipe_moe_act_mul,
                    pipe_moe_exp_matvec,
                    pipe_moe_down_accum,
                    cmd_pool,
                    cmd_buf,
                    fns,
                    info,
                    quant_label: if has_native_i2 {
                        if use_q4 { "I2_256+Q4_32" } else { "I2_256+Q8_32" }
                    } else if has_moe {
                        if use_q4 { "MoE-Q4_32" } else { "MoE-Q8_32" }
                    } else if use_q4 {
                        "Q4_32"
                    } else {
                        "Q8_32"
                    },
                    vram_bytes,
                    max_seq,
                    has_moe,
                    tokens: Vec::new(),
                    buf_x,
                    buf_x_batch,
                    buf_xn,
                    buf_q,
                    buf_k,
                    buf_v,
                    buf_attn,
                    buf_attn_n,
                    buf_proj,
                    buf_gate,
                    buf_up,
                    buf_ff_n,
                    buf_logits,
                    buf_moe_top_idx,
                    buf_moe_top_w,
                    buf_moe_gate,
                    buf_moe_up,
                    buf_moe_sh_proj,
                    param_bufs,
                    ds_copy_x,
                    ds_copy_x_self,
                    ds_res_proj,
                    ds_res_xn,
                    ds_res_out_norm,
                    ds_ffn_act,
                    ds_moe_act,
                    ds_moe_sh_add,
                    ds_out_norm,
                    ds_logit_post,
                    layers,
                    lm_head_chunks,
                })
            }
        }

        pub fn device_name(&self) -> &str {
            &self.info.name
        }

        pub fn quant_label(&self) -> &'static str {
            self.quant_label
        }

        pub fn vram_bytes(&self) -> usize {
            self.vram_bytes
        }

        pub fn max_seq(&self) -> usize {
            self.max_seq
        }

        pub fn seq_len(&self) -> usize {
            self.tokens.len()
        }

        pub fn reset_kv(&mut self) {
            self.tokens.clear();
        }

        pub fn truncate_kv(&mut self, len: usize) {
            if len < self.tokens.len() {
                self.tokens.truncate(len);
            }
        }

        pub fn common_prefix_len(&self, prompt: &[u32]) -> usize {
            let mut n = 0usize;
            let lim = self.tokens.len().min(prompt.len());
            while n < lim && self.tokens[n] == prompt[n] {
                n += 1;
            }
            n
        }

        #[inline]
        unsafe fn barrier(&self) {
            let mb = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            (self.fns.cmd_pipeline_barrier)(
                self.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }

        #[inline]
        unsafe fn dispatch_groups_2d(
            &self,
            pipe: VkPipeline,
            ds: VkDescriptorSet,
            pc: &[u32; VK_PC_WORDS],
            groups_x: u32,
            groups_y: u32,
        ) {
            (self.fns.cmd_bind_pipe)(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            (self.fns.cmd_bind_desc_sets)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pipe_layout,
                0,
                1,
                &ds,
                0,
                ptr::null(),
            );
            (self.fns.cmd_push_consts)(
                self.cmd_buf,
                self.pipe_layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                VK_PC_BYTES,
                pc.as_ptr() as *const c_void,
            );
            (self.fns.cmd_dispatch)(self.cmd_buf, groups_x.max(1), groups_y.max(1), 1);
        }

        #[inline]
        unsafe fn dispatch_groups(&self, pipe: VkPipeline, ds: VkDescriptorSet, pc: &[u32; VK_PC_WORDS], groups_x: u32) {
            self.dispatch_groups_2d(pipe, ds, pc, groups_x, 1);
        }

        #[inline]
        unsafe fn dispatch(&self, pipe: VkPipeline, ds: VkDescriptorSet, pc: &[u32; VK_PC_WORDS], threads: u32) {
            self.dispatch_groups(pipe, ds, pc, threads.div_ceil(64));
        }

        #[inline]
        unsafe fn dispatch_rmsnorm(&self, ds: VkDescriptorSet, n_heads: u32, head_dim: u32, eps_u: u32) {
            let pc = [n_heads, head_dim, eps_u, 0, 0, 0, 0, 0, 0, 0];
            self.dispatch_groups(self.pipe_rmsnorm, ds, &pc, n_heads);
        }

        #[inline]
        unsafe fn dispatch_res_add_rmsnorm(&self, ds: VkDescriptorSet, n_tokens: u32, d: u32, eps_u: u32, rs_u: u32) {
            let pc = [n_tokens, d, eps_u, rs_u, 0, 0, 0, 0, 0, 0];
            self.dispatch_groups(self.pipe_res_add_rmsnorm, ds, &pc, n_tokens);
        }

        #[inline]
        unsafe fn dispatch_mat_b(&self, mat: &VkLayerMat, batch: usize) {
            let pc = [mat.rows, mat.cols_pad, mat.bpr, mat.y_off, 0, 0, 0, 0, 0, 0];
            if batch == 4 {
                let pipe = if mat.is_i2 { self.pipe_matvec_i2_batch4 } else { self.pipe_matvec_batch4 };
                self.dispatch_groups(pipe, mat.desc_set, &pc, mat.rows.div_ceil(4));
            } else if mat.is_i2 {
                self.dispatch_groups(self.pipe_matvec_i2, mat.desc_set, &pc, mat.rows.div_ceil(4));
            } else if mat.rows >= 16_384 && mat.bpr <= 32 {
                // Proven Round 1D sweet spot: zero-barrier 64-rows/wg for huge-vocab small-d LM-heads!
                self.dispatch_groups(self.pipe_matvec_wide, mat.desc_set, &pc, mat.rows.div_ceil(64));
            } else {
                self.dispatch_groups(self.pipe_matvec, mat.desc_set, &pc, mat.rows.div_ceil(4));
            }
        }

        #[inline]
        unsafe fn write_embed_to_slice(
            model: &crate::gguf_model::GgufBitnetModel,
            token_id: u32,
            dst: &mut [f32],
        ) {
            use crate::gguf::f16_to_f32;
            use crate::gguf_model::EmbeddingTable;
            let cfg = &model.cfg;
            let d = cfg.d_model;
            let tid = (token_id as usize).min(cfg.vocab_size - 1);
            match &model.token_embd {
                EmbeddingTable::F16(v) => {
                    let row = &v[tid * d..(tid + 1) * d];
                    for i in 0..d {
                        dst[i] = f16_to_f32(row[i]);
                    }
                }
                EmbeddingTable::Q8(q) => q.dequant_row(tid, dst),
            }
            if cfg.embed_scale != 1.0 {
                let s = cfg.embed_scale;
                for v in dst.iter_mut() {
                    *v *= s;
                }
            }
        }

        /// Record all layer & optional LM-head dispatches for `batch` (`1` or `4`) consecutive tokens
        /// starting at `base_pos` into the currently open command buffer, using fused Residual-Add+RMSNorm
        /// and 4-token batched GEMM prefill!
        unsafe fn record_passes(
            &self,
            model: &crate::gguf_model::GgufBitnetModel,
            base_pos: usize,
            batch: usize,
            compute_logits: bool,
        ) {
            use crate::gguf_model::FfnActivation;
            let cfg = &model.cfg;
            let d = cfg.d_model;
            let q_dim = cfg.q_dim;
            let head_dim = cfg.head_dim;
            let kv_dim = cfg.n_kv_heads * head_dim;
            let kv_group = cfg.n_heads / cfg.n_kv_heads;
            let half = model.rope.inv_freqs().len() as u32;
            let neox_u = if cfg.neox_rope { 1u32 } else { 0u32 };
            let eps_u = cfg.rms_eps.to_bits();
            let rs_u = cfg.residual_scale.to_bits();
            let one_u = 1.0f32.to_bits();
            let attn_scale_u = cfg.attn_scale.to_bits();
            let attn_cap_u = cfg.attn_logit_softcap.to_bits();
            let act_mode = match cfg.ffn_act {
                FfnActivation::SiLU => 0u32,
                FfnActivation::ReLU2 => 1u32,
                FfnActivation::GeGLU => 2u32,
            };
            let b_u = batch as u32;
            let bd_u = (batch * d) as u32;
            let bdff_u = (batch * cfg.d_ff) as u32;
            let n_layers = self.layers.len();
            let mut xn_preloaded = false;

            for (li, layer) in self.layers.iter().enumerate() {
                if !xn_preloaded {
                    if let Some(ds) = layer.attn_norm_ds {
                        self.dispatch_rmsnorm(ds, b_u, d as u32, eps_u);
                        self.barrier();
                    }
                }

                // Q, K, V concurrent projections (reusing weights 4x during batched prefill!)
                self.dispatch_mat_b(&layer.wq, batch);
                self.dispatch_mat_b(&layer.wk, batch);
                self.dispatch_mat_b(&layer.wv, batch);
                self.barrier();

                let mut bias_any = false;
                if let Some(ds) = layer.q_bias_ds {
                    for t in 0..batch {
                        let pc = [q_dim as u32, one_u, (t * q_dim) as u32, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, ds, &pc, q_dim as u32);
                    }
                    bias_any = true;
                }
                if let Some(ds) = layer.k_bias_ds {
                    for t in 0..batch {
                        let pc = [kv_dim as u32, one_u, (t * kv_dim) as u32, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, ds, &pc, kv_dim as u32);
                    }
                    bias_any = true;
                }
                if let Some(ds) = layer.v_bias_ds {
                    for t in 0..batch {
                        let pc = [kv_dim as u32, one_u, (t * kv_dim) as u32, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, ds, &pc, kv_dim as u32);
                    }
                    bias_any = true;
                }
                if bias_any {
                    self.barrier();
                }

                let mut qkn_any = false;
                if let Some((ds, nh, hd)) = layer.q_norm_ds {
                    self.dispatch_rmsnorm(ds, nh * b_u, hd, eps_u);
                    qkn_any = true;
                }
                if let Some((ds, nh, hd)) = layer.k_norm_ds {
                    self.dispatch_rmsnorm(ds, nh * b_u, hd, eps_u);
                    qkn_any = true;
                }
                if qkn_any {
                    self.barrier();
                }

                if !layer.skip_rope {
                    for t in 0..batch {
                        let pos = (base_pos + t) as u32;
                        let pc_q = [cfg.n_heads as u32, head_dim as u32, half, pos, neox_u, (t * q_dim) as u32, 0, 0, 0, 0];
                        let pc_k = [cfg.n_kv_heads as u32, head_dim as u32, half, pos, neox_u, (t * kv_dim) as u32, 0, 0, 0, 0];
                        self.dispatch(self.pipe_rope, layer.rope_q_ds, &pc_q, (cfg.n_heads as u32) * half);
                        self.dispatch(self.pipe_rope, layer.rope_k_ds, &pc_k, (cfg.n_kv_heads as u32) * half);
                    }
                    self.barrier();
                }

                // Write K & V into GPU KV cache at `base_pos..base_pos+batch`
                for t in 0..batch {
                    let pos = base_pos + t;
                    let pc_kv = [kv_dim as u32, (pos * kv_dim) as u32, (t * kv_dim) as u32, 0, 0, 0, 0, 0, 0, 0];
                    self.dispatch(self.pipe_kv_write, layer.kv_write_ds, &pc_kv, kv_dim as u32);
                }
                self.barrier();

                // Online FlashAttention Causal GQA (concurrent across all `batch` tokens & all heads!)
                for t in 0..batch {
                    let seq_len = base_pos + t + 1;
                    let t_start = if layer.is_local_swa && cfg.sliding_window > 0 {
                        seq_len.saturating_sub(cfg.sliding_window)
                    } else {
                        0
                    };
                    let pc_attn = [
                        cfg.n_heads as u32,
                        head_dim as u32,
                        kv_dim as u32,
                        kv_group as u32,
                        t_start as u32,
                        seq_len as u32,
                        attn_scale_u,
                        attn_cap_u,
                        (t * q_dim) as u32,
                        0,
                    ];
                    self.dispatch_groups(self.pipe_gqa_attn, layer.gqa_ds, &pc_attn, cfg.n_heads as u32);
                }
                self.barrier();

                if let Some(ds) = layer.attn_sub_norm_ds {
                    self.dispatch_rmsnorm(ds, b_u, q_dim as u32, eps_u);
                    self.barrier();
                }
                self.dispatch_mat_b(&layer.wo, batch);
                self.barrier();

                if let Some(ds) = layer.res_ffn_norm_ds {
                    // Fused Residual-Add + FFN RMSNorm (saves 1 dispatch + 1 full barrier per layer!)
                    self.dispatch_res_add_rmsnorm(ds, b_u, d as u32, eps_u, rs_u);
                    self.barrier();
                } else {
                    if let Some(ds) = layer.post_attn_norm_ds {
                        self.dispatch_rmsnorm(ds, b_u, d as u32, eps_u);
                        self.barrier();
                        let pc_add = [bd_u, rs_u, 0, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, self.ds_res_xn, &pc_add, bd_u);
                        self.barrier();
                    } else {
                        let pc_add = [bd_u, rs_u, 0, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, self.ds_res_proj, &pc_add, bd_u);
                        self.barrier();
                    }
                    if let Some(ds) = layer.ffn_norm_ds {
                        self.dispatch_rmsnorm(ds, b_u, d as u32, eps_u);
                        self.barrier();
                    }
                }

                match &layer.ffn {
                    VkLayerFfn::Dense(df) => {
                        // Gate + Up concurrent projections
                        self.dispatch_mat_b(&df.w_gate, batch);
                        self.dispatch_mat_b(&df.w_up, batch);
                        self.barrier();

                        let pc_act = [bdff_u, act_mode, 0, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_ffn_act, self.ds_ffn_act, &pc_act, bdff_u);
                        self.barrier();

                        if let Some(ds) = df.ffn_sub_norm_ds {
                            self.dispatch_rmsnorm(ds, b_u, cfg.d_ff as u32, eps_u);
                            self.barrier();
                        }
                        self.dispatch_mat_b(&df.w_down, batch);
                        self.barrier();
                    }
                    VkLayerFfn::Moe(moe) => {
                        // 1. Router + Softmax + Top-k selector (1 workgroup of 64 threads)
                        let pc_rt = [
                            moe.n_experts,
                            d as u32,
                            moe.top_k,
                            moe.norm_weights,
                            moe.weights_scale_u,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ];
                        self.dispatch_groups(self.pipe_moe_router, moe.router_ds, &pc_rt, 1);
                        self.barrier();

                        // 2. Concurrent packed-VRAM Gate + Up projections across all top_k experts!
                        let pc_gu = [
                            moe.gate_all.rows,
                            moe.gate_all.cols_pad,
                            moe.gate_all.bpr,
                            moe.d_ff_exp_pad,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ];
                        self.dispatch_groups_2d(
                            self.pipe_moe_exp_matvec,
                            moe.gate_all.desc_set,
                            &pc_gu,
                            moe.gate_all.rows.div_ceil(4),
                            moe.top_k,
                        );
                        self.dispatch_groups_2d(
                            self.pipe_moe_exp_matvec,
                            moe.up_all.desc_set,
                            &pc_gu,
                            moe.up_all.rows.div_ceil(4),
                            moe.top_k,
                        );
                        self.barrier();

                        // 3. Weighted gated activation (scales by top_w[slot] and zeroes padding tail)
                        let total_exp = moe.top_k * moe.d_ff_exp_pad;
                        let pc_mact = [total_exp, act_mode, moe.d_ff_exp_pad, moe.d_ff_exp, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_moe_act_mul, self.ds_moe_act, &pc_mact, total_exp);
                        self.barrier();

                        // 4. Down projection accumulating all top_k selected experts into buf_proj
                        let pc_dn = [
                            moe.down_all.rows,
                            moe.down_all.cols_pad,
                            moe.down_all.bpr,
                            moe.top_k,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ];
                        self.dispatch_groups(
                            self.pipe_moe_down_accum,
                            moe.down_all.desc_set,
                            &pc_dn,
                            moe.down_all.rows.div_ceil(4),
                        );
                        self.barrier();

                        // 5. Optional always-active Shared Expert (Qwen-MoE / Granite-MoE / DeepSeek-MoE)
                        if let Some(sh) = &moe.shared {
                            self.dispatch_mat_b(&sh.w_gate, 1);
                            self.dispatch_mat_b(&sh.w_up, 1);
                            self.barrier();
                            let pc_sact = [sh.w_gate.rows, act_mode, 0, 0, 0, 0, 0, 0, 0, 0];
                            self.dispatch(self.pipe_ffn_act, self.ds_ffn_act, &pc_sact, sh.w_gate.rows);
                            self.barrier();
                            self.dispatch_mat_b(&sh.w_down, 1);
                            self.barrier();
                            let pc_sadd = [d as u32, one_u, 0, 0, 0, 0, 0, 0, 0, 0];
                            self.dispatch(self.pipe_vec_add, self.ds_moe_sh_add, &pc_sadd, d as u32);
                            self.barrier();
                        }
                    }
                }

                if li + 1 < n_layers {
                    if let Some(ds) = layer.res_next_attn_norm_ds {
                        // Fused Residual-Add + Next-Layer Attn RMSNorm (saves ANOTHER dispatch + barrier!)
                        self.dispatch_res_add_rmsnorm(ds, b_u, d as u32, eps_u, rs_u);
                        self.barrier();
                        xn_preloaded = true;
                    } else {
                        if let Some(ds) = layer.post_ffn_norm_ds {
                            self.dispatch_rmsnorm(ds, b_u, d as u32, eps_u);
                            self.barrier();
                            let pc_add = [bd_u, rs_u, 0, 0, 0, 0, 0, 0, 0, 0];
                            self.dispatch(self.pipe_vec_add, self.ds_res_xn, &pc_add, bd_u);
                            self.barrier();
                        } else {
                            let pc_add = [bd_u, rs_u, 0, 0, 0, 0, 0, 0, 0, 0];
                            self.dispatch(self.pipe_vec_add, self.ds_res_proj, &pc_add, bd_u);
                            self.barrier();
                        }
                        xn_preloaded = false;
                    }
                } else if compute_logits && batch == 1 && layer.post_ffn_norm_ds.is_none() {
                    // Fused Final Residual-Add + Output RMSNorm!
                    self.dispatch_res_add_rmsnorm(self.ds_res_out_norm, 1, d as u32, eps_u, rs_u);
                    self.barrier();
                    xn_preloaded = true;
                } else {
                    if let Some(ds) = layer.post_ffn_norm_ds {
                        self.dispatch_rmsnorm(ds, b_u, d as u32, eps_u);
                        self.barrier();
                        let pc_add = [bd_u, rs_u, 0, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, self.ds_res_xn, &pc_add, bd_u);
                        self.barrier();
                    } else {
                        let pc_add = [bd_u, rs_u, 0, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, self.ds_res_proj, &pc_add, bd_u);
                        self.barrier();
                    }
                    xn_preloaded = false;
                }
            }

            if compute_logits {
                if !xn_preloaded {
                    self.dispatch_rmsnorm(self.ds_out_norm, 1, d as u32, eps_u);
                    self.barrier();
                }

                for chunk in &self.lm_head_chunks {
                    self.dispatch_mat_b(chunk, 1);
                }
                let inv_ls = if cfg.logit_scale > 0.0 && cfg.logit_scale != 1.0 {
                    1.0 / cfg.logit_scale
                } else {
                    1.0
                };
                if inv_ls != 1.0 || cfg.final_logit_softcap > 0.0 {
                    self.barrier();
                    let pc_lp = [
                        cfg.vocab_size as u32,
                        inv_ls.to_bits(),
                        cfg.final_logit_softcap.to_bits(),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ];
                    self.dispatch(self.pipe_logit_post, self.ds_logit_post, &pc_lp, cfg.vocab_size as u32);
                }
            }
        }

        unsafe fn submit_and_wait(&self) -> Result<(), String> {
            let rc = (self.fns.end_cmd_buf)(self.cmd_buf);
            if rc != VK_SUCCESS {
                return Err(format!("vkEndCommandBuffer failed ({rc})"));
            }
            let si = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: ptr::null(),
                p_wait_dst_stage_mask: ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &self.cmd_buf,
                signal_semaphore_count: 0,
                p_signal_semaphores: ptr::null(),
            };
            let rc = (self.fns.queue_submit)(self.queue, 1, &si, 0);
            if rc != VK_SUCCESS {
                return Err(format!("vkQueueSubmit failed ({rc})"));
            }
            let rc = (self.fns.queue_wait_idle)(self.queue);
            if rc != VK_SUCCESS {
                return Err(format!("vkQueueWaitIdle failed ({rc})"));
            }
            Ok(())
        }

        /// Execute a full Transformer forward pass for `token_id` at `pos` inside GPU VRAM
        /// using **ONE single `vkQueueSubmit`**!
        pub fn forward_token(
            &mut self,
            model: &crate::gguf_model::GgufBitnetModel,
            token_id: u32,
            pos: usize,
            compute_logits: bool,
            logits_out: &mut [f32],
        ) -> Result<(), String> {
            if pos >= self.max_seq {
                return Err(format!(
                    "Vulkan KV cache capacity exceeded (pos={pos}, max_seq={})",
                    self.max_seq
                ));
            }
            let cfg = &model.cfg;
            let d = cfg.d_model;
            unsafe {
                let x_dst = std::slice::from_raw_parts_mut(self.buf_x.mapped as *mut f32, d);
                Self::write_embed_to_slice(model, token_id, x_dst);
            }
            if pos < self.tokens.len() {
                self.tokens[pos] = token_id;
                self.tokens.truncate(pos + 1);
            } else {
                self.tokens.push(token_id);
            }
            unsafe {
                let bi = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: ptr::null(),
                };
                let rc = (self.fns.begin_cmd_buf)(self.cmd_buf, &bi);
                if rc != VK_SUCCESS {
                    return Err(format!("vkBeginCommandBuffer failed ({rc})"));
                }
                self.record_passes(model, pos, 1, compute_logits);
                self.submit_and_wait()?;
                if compute_logits {
                    let n = logits_out.len().min(cfg.vocab_size);
                    ptr::copy_nonoverlapping(self.buf_logits.mapped, logits_out.as_mut_ptr() as *mut u8, n * 4);
                }
            }
            Ok(())
        }

        /// Incrementally prefill `prompt_ids` on GPU reusing any matching cached prefix in VRAM!
        /// Batches up to `64` consecutive prompt tokens into **ONE single `vkQueueSubmit`** to eliminate
        /// per-token CPU↔GPU driver round-trips!
        pub fn prefill_incremental(
            &mut self,
            model: &crate::gguf_model::GgufBitnetModel,
            prompt_ids: &[u32],
            logits_out: &mut [f32],
        ) -> Result<(usize, usize), String> {
            if prompt_ids.is_empty() {
                return Ok((0, 0));
            }
            if prompt_ids.len() > self.max_seq {
                return Err(format!(
                    "Vulkan KV cache capacity exceeded (prompt={}, max_seq={})",
                    prompt_ids.len(),
                    self.max_seq
                ));
            }
            let max_reuse = prompt_ids.len().saturating_sub(1);
            let reuse = self.common_prefix_len(prompt_ids).min(max_reuse);
            self.truncate_kv(reuse);
            let new_slice = &prompt_ids[reuse..];
            if new_slice.len() == 1 {
                self.forward_token(model, new_slice[0], reuse, true, logits_out)?;
                return Ok((reuse, 1));
            }
            let cfg = &model.cfg;
            let d = cfg.d_model;
            const PREFILL_CHUNK: usize = 64;
            let mut off = 0usize;
            while off < new_slice.len() {
                let end = (off + PREFILL_CHUNK).min(new_slice.len());
                let chunk = &new_slice[off..end];
                let is_final_chunk = end == new_slice.len();
                unsafe {
                    let batch_dst = std::slice::from_raw_parts_mut(self.buf_x_batch.mapped as *mut f32, chunk.len() * d);
                    for (bi_idx, &tid) in chunk.iter().enumerate() {
                        Self::write_embed_to_slice(model, tid, &mut batch_dst[bi_idx * d..(bi_idx + 1) * d]);
                        self.tokens.push(tid);
                    }
                    let bi = VkCommandBufferBeginInfo {
                        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                        p_next: ptr::null(),
                        flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                        p_inheritance_info: ptr::null(),
                    };
                    let rc = (self.fns.begin_cmd_buf)(self.cmd_buf, &bi);
                    if rc != VK_SUCCESS {
                        return Err(format!("vkBeginCommandBuffer failed ({rc})"));
                    }
                    let can_batch4 = !self.has_moe && (d % 32 == 0) && (cfg.q_dim % 32 == 0) && (cfg.d_ff % 32 == 0);
                    let mut bi_idx = 0usize;
                    while bi_idx < chunk.len() {
                        let rem = chunk.len() - bi_idx;
                        if can_batch4 && rem >= 4 {
                            let pos = reuse + off + bi_idx;
                            let n_elems = (4 * d) as u32;
                            let pc_cp = [n_elems, (bi_idx * d) as u32, 0, 0, 0, 0, 0, 0, 0, 0];
                            self.dispatch(self.pipe_copy_slice, self.ds_copy_x, &pc_cp, n_elems);
                            self.barrier();
                            self.record_passes(model, pos, 4, false);
                            self.barrier();
                            bi_idx += 4;
                            if is_final_chunk && bi_idx == chunk.len() {
                                // Copy final token slot 3 -> slot 0 and run output_norm + LM-head!
                                let pc_s3 = [d as u32, (3 * d) as u32, 0, 0, 0, 0, 0, 0, 0, 0];
                                self.dispatch(self.pipe_copy_slice, self.ds_copy_x_self, &pc_s3, d as u32);
                                self.barrier();
                                self.dispatch_rmsnorm(self.ds_out_norm, 1, d as u32, cfg.rms_eps.to_bits());
                                self.barrier();
                                for lmc in &self.lm_head_chunks {
                                    self.dispatch_mat_b(lmc, 1);
                                }
                                let inv_ls = if cfg.logit_scale > 0.0 && cfg.logit_scale != 1.0 {
                                    1.0 / cfg.logit_scale
                                } else {
                                    1.0
                                };
                                if inv_ls != 1.0 || cfg.final_logit_softcap > 0.0 {
                                    self.barrier();
                                    let pc_lp = [
                                        cfg.vocab_size as u32,
                                        inv_ls.to_bits(),
                                        cfg.final_logit_softcap.to_bits(),
                                        0, 0, 0, 0, 0, 0, 0,
                                    ];
                                    self.dispatch(self.pipe_logit_post, self.ds_logit_post, &pc_lp, cfg.vocab_size as u32);
                                }
                            }
                        } else {
                            let pos = reuse + off + bi_idx;
                            let is_last_tok = is_final_chunk && (bi_idx + 1 == chunk.len());
                            let pc_cp = [d as u32, (bi_idx * d) as u32, 0, 0, 0, 0, 0, 0, 0, 0];
                            self.dispatch(self.pipe_copy_slice, self.ds_copy_x, &pc_cp, d as u32);
                            self.barrier();
                            self.record_passes(model, pos, 1, is_last_tok);
                            if !is_last_tok {
                                self.barrier();
                            }
                            bi_idx += 1;
                        }
                    }
                    self.submit_and_wait()?;
                    if is_final_chunk {
                        let n = logits_out.len().min(cfg.vocab_size);
                        ptr::copy_nonoverlapping(self.buf_logits.mapped, logits_out.as_mut_ptr() as *mut u8, n * 4);
                    }
                }
                off = end;
            }
            Ok((reuse, new_slice.len()))
        }
    }

    // Vulkan handles & mapped buffers are owned exclusively by `VulkanTransformer` and only
    // mutated through `&mut self`, so moving across threads (e.g. inside `Mutex<EngineState>`)
    // satisfies Vulkan's host-synchronization contract.
    unsafe impl Send for VulkanTransformer {}

    impl Drop for VulkanTransformer {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.fns.queue_wait_idle)(self.queue);
                let free_hb = |hb: &HostBuffer| {
                    (self.fns.unmap_mem)(self.device, hb.mem);
                    (self.fns.destroy_buffer)(self.device, hb.buf, ptr::null());
                    (self.fns.free_mem)(self.device, hb.mem, ptr::null());
                };
                let free_mat = |m: &VkLayerMat| {
                    free_hb(&m.qs);
                    free_hb(&m.scales);
                };
                for l in &self.layers {
                    free_mat(&l.wq);
                    free_mat(&l.wk);
                    free_mat(&l.wv);
                    free_mat(&l.wo);
                    match &l.ffn {
                        VkLayerFfn::Dense(df) => {
                            free_mat(&df.w_gate);
                            free_mat(&df.w_up);
                            free_mat(&df.w_down);
                        }
                        VkLayerFfn::Moe(m) => {
                            free_mat(&m.gate_all);
                            free_mat(&m.up_all);
                            free_mat(&m.down_all);
                            if let Some(sh) = &m.shared {
                                free_mat(&sh.w_gate);
                                free_mat(&sh.w_up);
                                free_mat(&sh.w_down);
                            }
                        }
                    }
                    free_hb(&l.k_cache);
                    free_hb(&l.v_cache);
                }
                for c in &self.lm_head_chunks {
                    free_mat(c);
                }
                for p in &self.param_bufs {
                    free_hb(p);
                }
                for hb in [
                    &self.buf_x,
                    &self.buf_x_batch,
                    &self.buf_xn,
                    &self.buf_q,
                    &self.buf_k,
                    &self.buf_v,
                    &self.buf_attn,
                    &self.buf_attn_n,
                    &self.buf_proj,
                    &self.buf_gate,
                    &self.buf_up,
                    &self.buf_ff_n,
                    &self.buf_logits,
                    &self.buf_moe_top_idx,
                    &self.buf_moe_top_w,
                    &self.buf_moe_gate,
                    &self.buf_moe_up,
                    &self.buf_moe_sh_proj,
                ] {
                    free_hb(hb);
                }
                (self.fns.destroy_cmd_pool)(self.device, self.cmd_pool, ptr::null());
                (self.fns.destroy_desc_pool)(self.device, self.desc_pool, ptr::null());
                for pipe in [
                    self.pipe_matvec,
                    self.pipe_matvec_wide,
                    self.pipe_matvec_i2,
                    self.pipe_matvec_batch4,
                    self.pipe_matvec_i2_batch4,
                    self.pipe_rmsnorm,
                    self.pipe_res_add_rmsnorm,
                    self.pipe_vec_add,
                    self.pipe_rope,
                    self.pipe_kv_write,
                    self.pipe_gqa_attn,
                    self.pipe_ffn_act,
                    self.pipe_logit_post,
                    self.pipe_copy_slice,
                    self.pipe_moe_router,
                    self.pipe_moe_act_mul,
                    self.pipe_moe_exp_matvec,
                    self.pipe_moe_down_accum,
                ] {
                    (self.fns.destroy_pipe)(self.device, pipe, ptr::null());
                }
                (self.fns.destroy_pipe_layout)(self.device, self.pipe_layout, ptr::null());
                (self.fns.destroy_desc_set_layout)(self.device, self.desc_layout, ptr::null());
                (self.fns.destroy_device)(self.device, ptr::null());
                (self.fns.destroy_instance)(self.instance, ptr::null());
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native_vk::{VulkanComputeContext, VulkanLmHead, VulkanMatrix, VulkanTransformer};

#[cfg(not(target_arch = "wasm32"))]
pub fn probe_vulkan() -> Result<VulkanDeviceInfo, String> {
    native_vk::probe_vulkan_native()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_spirv_stream(name: &str, spv: &[u32]) {
        assert!(spv.len() > 40, "{name}: SPIR-V stream unexpectedly short");
        assert_eq!(spv[0], 0x0723_0203, "{name}: SPIR-V magic mismatch");
        assert_eq!(spv[1], 0x0001_0000, "{name}: SPIR-V 1.0 version expected");
        assert!(spv[3] > 15, "{name}: SPIR-V ID bound too small");
        assert_eq!(spv[4], 0, "{name}: SPIR-V schema must be 0");
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            assert!(wc >= 1, "{name}: zero-length SPIR-V instruction at word {i}");
            i += wc;
        }
        assert_eq!(i, spv.len(), "{name}: SPIR-V instruction stream misaligned");
    }

    #[test]
    fn spirv_emit_all_9_transformer_shaders_valid_streams() {
        verify_spirv_stream("matvec_q4", &emit_matvec_spirv(true));
        verify_spirv_stream("matvec_q8", &emit_matvec_spirv(false));
        verify_spirv_stream("matvec_i2", &emit_matvec_spirv_kind(2));
        verify_spirv_stream("rmsnorm", &emit_rmsnorm_spirv());
        verify_spirv_stream("vec_add", &emit_vec_add_spirv());
        verify_spirv_stream("rope", &emit_rope_spirv());
        verify_spirv_stream("kv_write", &emit_kv_write_spirv());
        verify_spirv_stream("gqa_attn", &emit_gqa_attn_spirv());
        verify_spirv_stream("ffn_act_mul", &emit_ffn_act_mul_spirv());
        verify_spirv_stream("logit_post", &emit_logit_post_spirv());
        verify_spirv_stream("copy_slice", &emit_copy_slice_spirv());
        verify_spirv_stream("moe_router_topk", &emit_moe_router_topk_spirv());
        verify_spirv_stream("moe_act_mul", &emit_moe_act_mul_spirv());
        verify_spirv_stream("moe_matvec_q4", &emit_moe_matvec_spirv(true, false));
        verify_spirv_stream("moe_matvec_q8", &emit_moe_matvec_spirv(false, false));
        verify_spirv_stream("moe_down_q4", &emit_moe_matvec_spirv(true, true));
        verify_spirv_stream("moe_down_q8", &emit_moe_matvec_spirv(false, true));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn vulkan_live_compute_parity_if_driver_available() {
        // Gracefully skips on headless CI runners without a Vulkan GPU,
        // and runs a full real-silicon GPU Q4_32 + Q8_32 parity test when present!
        let mut ctx = match VulkanComputeContext::new(1024, 1024) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[vulkan test] skipped (no runtime Vulkan compute device): {e}");
                return;
            }
        };
        let r4 = ctx.benchmark_matvec(128, 256, true, 2).expect("Vulkan Q4_32 compute failed");
        eprintln!("[vulkan test] LIVE GPU={} | Q4_32 avg={:.3}ms ({:.2} GMAC/s) max_err={:.2e}", r4.device_name, r4.avg_ms, r4.gmac_s, r4.max_abs_err);
        assert!(r4.max_abs_err < 1e-3, "Vulkan Q4_32 GPU vs CPU error too large: {}", r4.max_abs_err);
        let r8 = ctx.benchmark_matvec(128, 256, false, 2).expect("Vulkan Q8_32 compute failed");
        eprintln!("[vulkan test] LIVE GPU={} | Q8_32 avg={:.3}ms ({:.2} GMAC/s) max_err={:.2e}", r8.device_name, r8.avg_ms, r8.gmac_s, r8.max_abs_err);
        assert!(r8.max_abs_err < 1e-3, "Vulkan Q8_32 GPU vs CPU error too large: {}", r8.max_abs_err);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn vulkan_full_transformer_matches_cpu_parity_if_driver_available() {
        if probe_vulkan().is_err() {
            return;
        }
        let bytes = crate::gguf_model::build_demo_bitnet_gguf_bytes();
        let gguf = crate::gguf::GgufFile::parse(&bytes).expect("parse synth gguf");
        let model = crate::gguf_model::GgufBitnetModel::from_gguf(&gguf).expect("load synth model");
        let pool = crate::tmac::TmacPool::new(2);
        let mut cache = crate::gguf_model::GgufKvCache::new(model.cfg.n_layers);
        let mut sc = crate::gguf_model::ForwardScratch::new(&model.cfg);

        // Compare full-model Vulkan GPU (Q8_32 & Q4_32) vs CPU across a 4-token prompt!
        let prompt = [1u32, 7, 13, 29];
        model.prefill_incremental(&prompt, &mut cache, &mut sc, &pool);
        let cpu_top = sc.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;

        for use_q4 in [false, true] {
            let mut vk = VulkanTransformer::from_model(&model, use_q4, 128).expect("VulkanTransformer init");
            let mut vk_logits = vec![0.0f32; model.cfg.vocab_size];
            vk.prefill_incremental(&model, &prompt, &mut vk_logits).expect("Vulkan prefill");

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for i in 0..model.cfg.vocab_size {
                let a = sc.logits[i] as f64;
                let b = vk_logits[i] as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            let vk_top = vk_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            eprintln!(
                "[vulkan full-llm test] LIVE GPU={} ({}, {:.2} MB VRAM) | cosine={:.6} | cpu_top={cpu_top} vk_top={vk_top}",
                vk.device_name(),
                vk.quant_label(),
                vk.vram_bytes() as f64 / (1024.0 * 1024.0),
                cos
            );
            assert_eq!(cpu_top, vk_top, "Vulkan {} argmax token diverged from CPU!", vk.quant_label());
            let min_cos = if use_q4 { 0.95 } else { 0.995 };
            assert!(cos > min_cos, "Vulkan {} logit cosine too low: {cos}", vk.quant_label());
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn vulkan_sparse_moe_matches_cpu_parity_if_driver_available() {
        if probe_vulkan().is_err() {
            return;
        }
        use crate::gguf::{GgmlType, GgufFile, GgufValue, GgufWriter};
        use crate::tokenizer::BpeTokenizer;
        let tok = BpeTokenizer::demo_bpe();
        let d_model = 64usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let kv_dim = 32usize;
        let d_ff_exp = 64usize;
        let n_experts = 6usize;
        let top_k = 2usize;
        let vocab_size = tok.vocab.len();
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let synth = |rows: usize, cols: usize, scale: f32, seed: u64| -> Vec<f32> {
            let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
            (0..rows * cols)
                .map(|_| {
                    st ^= st >> 12;
                    st ^= st << 25;
                    st ^= st >> 27;
                    let u = (st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u64 << 24) as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };

        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::Str("granitemoe".into()));
        w.add_kv("general.name", GgufValue::Str("granite-moe-vk-test".into()));
        w.add_kv("granitemoe.block_count", GgufValue::U32(2));
        w.add_kv("granitemoe.embedding_length", GgufValue::U32(d_model as u32));
        w.add_kv("granitemoe.attention.head_count", GgufValue::U32(n_heads as u32));
        w.add_kv("granitemoe.attention.head_count_kv", GgufValue::U32(n_kv_heads as u32));
        w.add_kv("granitemoe.feed_forward_length", GgufValue::U32(d_ff_exp as u32));
        w.add_kv("granitemoe.expert_count", GgufValue::U32(n_experts as u32));
        w.add_kv("granitemoe.expert_used_count", GgufValue::U32(top_k as u32));
        w.add_kv("granitemoe.embedding_scale", GgufValue::F32(6.0));
        w.add_kv("granitemoe.residual_scale", GgufValue::F32(0.25));
        w.add_kv("granitemoe.logit_scale", GgufValue::F32(4.0));
        w.add_kv("tokenizer.ggml.model", GgufValue::Str("gpt2".into()));
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(8, tok.vocab.iter().cloned().map(GgufValue::Str).collect()));
        w.add_kv("tokenizer.ggml.merges", GgufValue::Array(8, tok.merges_as_strings().into_iter().map(GgufValue::Str).collect()));

        let emb = synth(vocab_size, d_model, 0.14, 701);
        w.add_tensor("token_embd.weight", vec![d_model as u64, vocab_size as u64], GgmlType::F32, f32_bytes(&emb));
        let ones = vec![1.0f32; d_model];
        w.add_tensor("output_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        for l in 0..2u64 {
            let pfx = format!("blk.{l}");
            w.add_tensor(format!("{pfx}.attn_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
            w.add_tensor(format!("{pfx}.ffn_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
            w.add_tensor(format!("{pfx}.attn_q.weight"), vec![d_model as u64, d_model as u64], GgmlType::F32, f32_bytes(&synth(d_model, d_model, 0.12, 800 + l * 20)));
            w.add_tensor(format!("{pfx}.attn_k.weight"), vec![d_model as u64, kv_dim as u64], GgmlType::F32, f32_bytes(&synth(kv_dim, d_model, 0.12, 801 + l * 20)));
            w.add_tensor(format!("{pfx}.attn_v.weight"), vec![d_model as u64, kv_dim as u64], GgmlType::F32, f32_bytes(&synth(kv_dim, d_model, 0.12, 802 + l * 20)));
            w.add_tensor(format!("{pfx}.attn_output.weight"), vec![d_model as u64, d_model as u64], GgmlType::F32, f32_bytes(&synth(d_model, d_model, 0.12, 803 + l * 20)));
            w.add_tensor(format!("{pfx}.ffn_gate_inp.weight"), vec![d_model as u64, n_experts as u64], GgmlType::F32, f32_bytes(&synth(n_experts, d_model, 0.35, 804 + l * 20)));
            w.add_tensor(format!("{pfx}.ffn_gate_exps.weight"), vec![d_model as u64, d_ff_exp as u64, n_experts as u64], GgmlType::F32, f32_bytes(&synth(n_experts * d_ff_exp, d_model, 0.12, 805 + l * 20)));
            w.add_tensor(format!("{pfx}.ffn_up_exps.weight"), vec![d_model as u64, d_ff_exp as u64, n_experts as u64], GgmlType::F32, f32_bytes(&synth(n_experts * d_ff_exp, d_model, 0.12, 806 + l * 20)));
            w.add_tensor(format!("{pfx}.ffn_down_exps.weight"), vec![d_ff_exp as u64, d_model as u64, n_experts as u64], GgmlType::F32, f32_bytes(&synth(n_experts * d_model, d_ff_exp, 0.12, 807 + l * 20)));
        }

        let gguf = GgufFile::parse(&w.to_bytes()).expect("parse synth moe gguf");
        let model = crate::gguf_model::GgufBitnetModel::from_gguf(&gguf).expect("load synth moe model");
        let pool = crate::tmac::TmacPool::new(2);
        let mut cache = crate::gguf_model::GgufKvCache::new(model.cfg.n_layers);
        let mut sc = crate::gguf_model::ForwardScratch::new(&model.cfg);

        let prompt = [1u32, 4, 11, 22, 5];
        model.prefill_incremental(&prompt, &mut cache, &mut sc, &pool);
        let cpu_top = sc.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;

        for use_q4 in [false, true] {
            let mut vk = VulkanTransformer::from_model(&model, use_q4, 128).expect("Vulkan MoE init");
            let mut vk_logits = vec![0.0f32; model.cfg.vocab_size];
            vk.prefill_incremental(&model, &prompt, &mut vk_logits).expect("Vulkan MoE prefill");

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for i in 0..model.cfg.vocab_size {
                let a = sc.logits[i] as f64;
                let b = vk_logits[i] as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            let vk_top = vk_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            eprintln!(
                "[vulkan moe test] LIVE GPU={} ({}, {:.2} MB VRAM) | cosine={:.6} | cpu_top={cpu_top} vk_top={vk_top}",
                vk.device_name(),
                vk.quant_label(),
                vk.vram_bytes() as f64 / (1024.0 * 1024.0),
                cos
            );
            assert_eq!(cpu_top, vk_top, "Vulkan MoE {} argmax token diverged from CPU!", vk.quant_label());
            let min_cos = if use_q4 { 0.98 } else { 0.999 };
            assert!(cos > min_cos, "Vulkan MoE {} logit cosine too low: {cos}", vk.quant_label());
        }
    }
}
