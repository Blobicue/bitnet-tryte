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

/// Emit a complete SPIR-V 1.0 compute shader for quantized matrix-vector multiply:
/// - `is_q4 == true` : `Q4_32` (`4` `u32` words = `32` unsigned 4-bit nibbles `(nib - 8.0) * scale`)
/// - `is_q4 == false`: `Q8_32` (`8` `u32` words = `32` signed `i8` bytes `s8 * scale`)
///
/// Bindings (Descriptor Set 0, `Uniform` + `BufferBlock`):
/// - binding 0: `u32 qs[]`
/// - binding 1: `f32 scales[]`
/// - binding 2: `f32 x[]`
/// - binding 3: `f32 y[]`
/// Push constants: `{ rows: u32, cols_pad: u32, bpr: u32, pad: u32 }`.
/// Workgroup size: `(64, 1, 1)` — 1 invocation per output row `r = gl_GlobalInvocationID.x`.
pub fn emit_matvec_spirv(is_q4: bool) -> Vec<u32> {
    let mut b = SpvBuilder::new();

    // OpCapability Shader(1)
    SpvBuilder::push_inst(&mut b.caps, 17, &[1]);

    // Types
    let t_void = b.id();
    let t_fn = b.id();
    let t_bool = b.id();
    let t_u32 = b.id();
    let t_i32 = b.id();
    let t_f32 = b.id();
    let t_v3u32 = b.id();
    let t_rt_u32 = b.id();
    let t_rt_f32 = b.id();
    let t_buf_u32 = b.id();
    let t_buf_f32 = b.id();
    let t_pc_struct = b.id();

    let t_ptr_in_v3u32 = b.id();
    let t_ptr_in_u32 = b.id();
    let t_ptr_uni_buf_u32 = b.id();
    let t_ptr_uni_buf_f32 = b.id();
    let t_ptr_uni_u32 = b.id();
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
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_u32, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[t_rt_f32, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_u32, t_rt_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_buf_f32, t_rt_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[t_pc_struct, t_u32, t_u32, t_u32, t_u32]);

    // Pointer types (Storage classes: Input=1, Uniform=2, Function=7, PushConstant=9)
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_v3u32, 1, t_v3u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_in_u32, 1, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf_u32, 2, t_buf_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_buf_f32, 2, t_buf_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_u32, 2, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_uni_f32, 2, t_f32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc_struct, 9, t_pc_struct]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_pc_u32, 9, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_u32, 7, t_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[t_ptr_fn_f32, 7, t_f32]);

    // Constants
    let c_u0 = b.id();
    let c_u1 = b.id();
    let c_u2 = b.id();
    let c_u4 = b.id();
    let c_u8 = b.id();
    let c_u32 = b.id();
    let c_i0 = b.id();
    let c_i2 = b.id();
    let c_f0 = b.id();
    let c_f8 = b.id();
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u0, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u1, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u2, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u4, 4]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u8, 8]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, c_u32, 32]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i0, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i2, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_f0, 0.0f32.to_bits()]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_f32, c_f8, 8.0f32.to_bits()]);

    // Bit-offset & element-offset constants for unrolled inner byte/nibble loop
    let mut bit_offs = Vec::new();
    let mut elem_offs = Vec::new();
    let elems_per_word = if is_q4 { 8u32 } else { 4u32 };
    let bit_width = if is_q4 { 4u32 } else { 8u32 };
    for k in 0..elems_per_word {
        let bo = b.id();
        SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, bo, k * bit_width]);
        bit_offs.push(bo);
        let eo = b.id();
        SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_u32, eo, k]);
        elem_offs.push(eo);
    }

    // Global variables
    let v_gid = b.id();
    let v_qs = b.id();
    let v_scales = b.id();
    let v_x = b.id();
    let v_y = b.id();
    let v_pc = b.id();
    let fn_main = b.id();

    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_in_v3u32, v_gid, 1]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_u32, v_qs, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_f32, v_scales, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_f32, v_x, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_uni_buf_f32, v_y, 2]);
    SpvBuilder::push_inst(&mut b.globals, 59, &[t_ptr_pc_struct, v_pc, 9]);

    // Entry point & LocalSize(64, 1, 1)
    let mut ep = vec![5, fn_main]; // GLCompute = 5
    ep.extend_from_slice(&SpvBuilder::str_words("main"));
    ep.push(v_gid);
    SpvBuilder::push_inst(&mut b.entries, 15, &ep);
    SpvBuilder::push_inst(&mut b.modes, 16, &[fn_main, 17, 64, 1, 1]); // LocalSize = 17

    // Decorations (ArrayStride=6, BufferBlock=3, Block=2, BuiltIn=11/GlobalInvocationId=28, DescriptorSet=34, Binding=33, Offset=35)
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_u32, 6, 4]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_rt_f32, 6, 4]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_u32, 3]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_buf_f32, 3]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_u32, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_buf_f32, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[t_pc_struct, 2]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_pc_struct, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_pc_struct, 1, 35, 4]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_pc_struct, 2, 35, 8]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[t_pc_struct, 3, 35, 12]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[v_gid, 11, 28]);
    for (idx, var) in [v_qs, v_scales, v_x, v_y].iter().enumerate() {
        SpvBuilder::push_inst(&mut b.decorations, 71, &[*var, 34, 0]);
        SpvBuilder::push_inst(&mut b.decorations, 71, &[*var, 33, idx as u32]);
    }

    // Function body
    let lbl_entry = b.id();
    let lbl_ret_early = b.id();
    let lbl_work = b.id();
    let lbl_blk_hdr = b.id();
    let lbl_blk_body = b.id();
    let lbl_blk_cont = b.id();
    let lbl_blk_end = b.id();
    let lbl_w_hdr = b.id();
    let lbl_w_body = b.id();
    let lbl_w_cont = b.id();
    let lbl_w_end = b.id();

    let var_acc = b.id();
    let var_blk = b.id();
    let var_wi = b.id();
    let var_bsum = b.id();

    // OpFunction
    SpvBuilder::push_inst(&mut b.code, 54, &[t_void, fn_main, 0, t_fn]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_entry]);

    // Function-scope variables MUST appear at start of entry block
    SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_f32, var_acc, 7]);
    SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_u32, var_blk, 7]);
    SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_u32, var_wi, 7]);
    SpvBuilder::push_inst(&mut b.code, 59, &[t_ptr_fn_f32, var_bsum, 7]);

    // r = gl_GlobalInvocationID.x
    let p_gidx = b.id();
    let r = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_in_u32, p_gidx, v_gid, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, r, p_gidx]);

    // rows = pc.rows; bpr = pc.bpr
    let p_rows = b.id();
    let rows = b.id();
    let p_bpr = b.id();
    let bpr = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_rows, v_pc, c_i0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, rows, p_rows]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_bpr, v_pc, c_i2]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, bpr, p_bpr]);

    // if (r >= rows) return;
    let cmp_oob = b.id();
    SpvBuilder::push_inst(&mut b.code, 174, &[t_bool, cmp_oob, r, rows]); // OpUGreaterThanEqual
    SpvBuilder::push_inst(&mut b.code, 247, &[lbl_work, 0]); // OpSelectionMerge
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_oob, lbl_ret_early, lbl_work]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_ret_early]);
    SpvBuilder::push_inst(&mut b.code, 253, &[]); // OpReturn

    // Main work block
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_work]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_acc, c_f0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_blk, c_u0]);
    let row_blk_base = b.id();
    SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, row_blk_base, r, bpr]); // r * bpr
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_blk_hdr]);

    // Outer loop: for (blk = 0; blk < bpr; blk++)
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_blk_hdr]);
    let blk = b.id();
    let cmp_blk = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, blk, var_blk]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_blk, blk, bpr]); // OpULessThan
    SpvBuilder::push_inst(&mut b.code, 246, &[lbl_blk_end, lbl_blk_cont, 0]); // OpLoopMerge
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_blk, lbl_blk_body, lbl_blk_end]);

    // Outer body
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_blk_body]);
    let blk_idx = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, blk_idx, row_blk_base, blk]);
    let p_sc = b.id();
    let sc = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_sc, v_scales, c_i0, blk_idx]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, sc, p_sc]);

    let words_per_blk_c = if is_q4 { c_u4 } else { c_u8 };
    let elems_per_word_c = if is_q4 { c_u8 } else { c_u4 };
    let qs_blk_base = b.id();
    let x_blk_base = b.id();
    SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, qs_blk_base, blk_idx, words_per_blk_c]);
    SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, x_blk_base, blk, c_u32]);

    SpvBuilder::push_inst(&mut b.code, 62, &[var_bsum, c_f0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_wi, c_u0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_w_hdr]);

    // Inner loop: for (wi = 0; wi < words_per_blk; wi++)
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_w_hdr]);
    let wi = b.id();
    let cmp_w = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, wi, var_wi]);
    SpvBuilder::push_inst(&mut b.code, 176, &[t_bool, cmp_w, wi, words_per_blk_c]);
    SpvBuilder::push_inst(&mut b.code, 246, &[lbl_w_end, lbl_w_cont, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[cmp_w, lbl_w_body, lbl_w_end]);

    // Inner body: load 1 packed u32 word and unroll 8 nibbles (Q4_32) or 4 signed bytes (Q8_32)
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_w_body]);
    let qs_i = b.id();
    let p_word = b.id();
    let word = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, qs_i, qs_blk_base, wi]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_u32, p_word, v_qs, c_i0, qs_i]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, word, p_word]);

    let wi_off = b.id();
    let x_word_base = b.id();
    SpvBuilder::push_inst(&mut b.code, 132, &[t_u32, wi_off, wi, elems_per_word_c]);
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, x_word_base, x_blk_base, wi_off]);

    let mut running_sum = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, running_sum, var_bsum]);

    let width_c = if is_q4 { c_u4 } else { c_u8 };
    let word_i32 = if !is_q4 {
        let wi32 = b.id();
        SpvBuilder::push_inst(&mut b.code, 124, &[t_i32, wi32, word]); // OpBitcast u32 -> i32
        wi32
    } else {
        0
    };

    for k in 0..(elems_per_word as usize) {
        let w_f = if is_q4 {
            let nib = b.id();
            let nf = b.id();
            let wf = b.id();
            // OpBitFieldUExtract (203)
            SpvBuilder::push_inst(&mut b.code, 203, &[t_u32, nib, word, bit_offs[k], width_c]);
            SpvBuilder::push_inst(&mut b.code, 112, &[t_f32, nf, nib]); // OpConvertUToF
            SpvBuilder::push_inst(&mut b.code, 131, &[t_f32, wf, nf, c_f8]); // OpFSub (nib - 8.0)
            wf
        } else {
            let s8 = b.id();
            let wf = b.id();
            // OpBitFieldSExtract (202)
            SpvBuilder::push_inst(&mut b.code, 202, &[t_i32, s8, word_i32, bit_offs[k], width_c]);
            SpvBuilder::push_inst(&mut b.code, 111, &[t_f32, wf, s8]); // OpConvertSToF
            wf
        };
        let x_idx = b.id();
        let p_xv = b.id();
        let xv = b.id();
        let prod = b.id();
        let next_sum = b.id();
        SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, x_idx, x_word_base, elem_offs[k]]);
        SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_xv, v_x, c_i0, x_idx]);
        SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, xv, p_xv]);
        SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, prod, w_f, xv]); // OpFMul
        SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, next_sum, running_sum, prod]); // OpFAdd
        running_sum = next_sum;
    }
    SpvBuilder::push_inst(&mut b.code, 62, &[var_bsum, running_sum]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_w_cont]);

    // Inner continue: wi += 1
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_w_cont]);
    let wi_next = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, wi_next, wi, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_wi, wi_next]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_w_hdr]);

    // Inner end: acc += bsum * sc
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_w_end]);
    let bsum_final = b.id();
    let scaled = b.id();
    let acc_old = b.id();
    let acc_new = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, bsum_final, var_bsum]);
    SpvBuilder::push_inst(&mut b.code, 133, &[t_f32, scaled, bsum_final, sc]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, acc_old, var_acc]);
    SpvBuilder::push_inst(&mut b.code, 129, &[t_f32, acc_new, acc_old, scaled]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_acc, acc_new]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_blk_cont]);

    // Outer continue: blk += 1
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_blk_cont]);
    let blk_next = b.id();
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, blk_next, blk, c_u1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_blk, blk_next]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_blk_hdr]);

    // Outer end: y[r] = acc; return;
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_blk_end]);
    let acc_out = b.id();
    let p_yr = b.id();
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, acc_out, var_acc]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_yr, v_y, c_i0, r]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_yr, acc_out]);
    SpvBuilder::push_inst(&mut b.code, 253, &[]);
    SpvBuilder::push_inst(&mut b.code, 56, &[]); // OpFunctionEnd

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

    const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
    const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x0000_0020;
    const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
    const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;
    const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
    const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;
    const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
    const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x0000_0002;
    const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x0000_0001;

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

                // Pipeline layout with 16-byte push constants
                let pc_range = VkPushConstantRange {
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    offset: 0,
                    size: 16,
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
                    queue_submit,
                    queue_wait_idle,
                };

                let x_buf = Self::alloc_host_buf_raw(device, &mem_props, &fns, (max_x_elems.max(64) * 4) as u64)?;
                let y_buf = Self::alloc_host_buf_raw(device, &mem_props, &fns, (max_y_elems.max(64) * 4) as u64)?;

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

        unsafe fn alloc_host_buf_raw(
            device: VkDevice,
            mem_props: &VkPhysicalDeviceMemoryProperties,
            fns: &VkFns,
            size: u64,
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
            let mem_idx = Self::find_mem_type(
                mem_props,
                reqs.memory_type_bits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            )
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
                let pc = [mat.rows as u32, mat.cols_pad as u32, mat.bpr as u32, 0u32];
                (self.fns.cmd_push_consts)(
                    self.cmd_buf,
                    self.pipe_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    16,
                    pc.as_ptr() as *const c_void,
                );
                let groups_x = ((mat.rows as u32) + 63) / 64;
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
}

#[cfg(not(target_arch = "wasm32"))]
pub use native_vk::{VulkanComputeContext, VulkanLmHead, VulkanMatrix};

#[cfg(not(target_arch = "wasm32"))]
pub fn probe_vulkan() -> Result<VulkanDeviceInfo, String> {
    native_vk::probe_vulkan_native()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_emit_q4_and_q8_valid_headers_and_bounds() {
        for is_q4 in [true, false] {
            let spv = emit_matvec_spirv(is_q4);
            assert!(spv.len() > 80);
            assert_eq!(spv[0], 0x0723_0203, "SPIR-V magic mismatch");
            assert_eq!(spv[1], 0x0001_0000, "SPIR-V 1.0 version expected");
            assert!(spv[3] > 20, "SPIR-V ID bound should be > 20");
            assert_eq!(spv[4], 0, "SPIR-V schema must be 0");
            // Walk instruction stream from word 5 and confirm exact termination
            let mut i = 5usize;
            while i < spv.len() {
                let wc = (spv[i] >> 16) as usize;
                assert!(wc >= 1, "zero-length SPIR-V instruction at word {i}");
                i += wc;
            }
            assert_eq!(i, spv.len(), "SPIR-V instruction stream misaligned");
        }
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
}
