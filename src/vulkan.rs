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
    let mut pc_fields = vec![t_pc_struct];
    for _ in 0..VK_PC_WORDS {
        pc_fields.push(t_u32);
    }
    SpvBuilder::push_inst(&mut b.types_consts, 30, &pc_fields);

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
    let c_i3 = b.id();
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
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[t_i32, c_i3, 3]);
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
    for m in 0..(VK_PC_WORDS as u32) {
        SpvBuilder::push_inst(&mut b.decorations, 72, &[t_pc_struct, m, 35, m * 4]);
    }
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

    // Outer end: y[y_off + r] = acc; return;
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_blk_end]);
    let p_yoff = b.id();
    let y_off = b.id();
    let y_idx = b.id();
    let acc_out = b.id();
    let p_yr = b.id();
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_pc_u32, p_yoff, v_pc, c_i3]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_u32, y_off, p_yoff]);
    SpvBuilder::push_inst(&mut b.code, 128, &[t_u32, y_idx, y_off, r]);
    SpvBuilder::push_inst(&mut b.code, 61, &[t_f32, acc_out, var_acc]);
    SpvBuilder::push_inst(&mut b.code, 65, &[t_ptr_uni_f32, p_yr, v_y, c_i0, y_idx]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_yr, acc_out]);
    SpvBuilder::push_inst(&mut b.code, 253, &[]);
    SpvBuilder::push_inst(&mut b.code, 56, &[]); // OpFunctionEnd

    b.finish()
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
    t_ptr_fn_u32: u32,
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
            t_ptr_fn_u32,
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

    fn fn_var_u32(&mut self) -> u32 {
        let v = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, 59, &[self.t_ptr_fn_u32, v, 7]);
        v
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

    fn load_var_u32(&mut self, var: u32) -> u32 {
        let v = self.b.id();
        SpvBuilder::push_inst(&mut self.b.code, 61, &[self.t_u32, v, var]);
        v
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

/// Emit SPIR-V 1.0 RMSNorm shader (full-vector OR per-head QK-Norm, safe in-place or out-of-place).
/// Bindings: `0: src`, `1: weight`, `2: dst`. Push constants: `pc0=n_heads, pc1=head_dim, pc2=eps_bits`.
pub fn emit_rmsnorm_spirv() -> Vec<u32> {
    let mut s = SpvF32Shader::new(64);
    let c_u1 = s.const_u32(1);
    let c_f0 = s.const_f32(0.0);
    s.begin_main();
    let var_i = s.fn_var_u32();
    let var_ss = s.fn_var_f32();
    let var_j = s.fn_var_u32();

    let h = s.load_gid_x();
    let n_heads = s.load_pc_u32(0);
    let head_dim = s.load_pc_u32(1);
    let eps = s.load_pc_f32(2);
    s.guard_oob_return(h, n_heads);

    let base = s.op2(132, s.t_u32, h, head_dim);
    s.store_var(var_ss, c_f0);
    s.store_var(var_i, s.c_u0);

    // Loop 1: sum of squares
    let l1_hdr = s.b.id();
    let l1_body = s.b.id();
    let l1_cont = s.b.id();
    let l1_end = s.b.id();
    SpvBuilder::push_inst(&mut s.b.code, 249, &[l1_hdr]);
    s.label(l1_hdr);
    let i = s.load_var_u32(var_i);
    let cmp1 = s.op2(176, s.t_bool, i, head_dim);
    SpvBuilder::push_inst(&mut s.b.code, 246, &[l1_end, l1_cont, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[cmp1, l1_body, l1_end]);
    s.label(l1_body);
    let idx1 = s.op2(128, s.t_u32, base, i);
    let xv = s.load_buf(0, idx1);
    let sq = s.op2(133, s.t_f32, xv, xv);
    let ss_old = s.load_var_f32(var_ss);
    let ss_new = s.op2(129, s.t_f32, ss_old, sq);
    s.store_var(var_ss, ss_new);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[l1_cont]);
    s.label(l1_cont);
    let i_next = s.op2(128, s.t_u32, i, c_u1);
    s.store_var(var_i, i_next);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[l1_hdr]);

    s.label(l1_end);
    let ss_tot = s.load_var_f32(var_ss);
    let hd_f = s.op1(112, s.t_f32, head_dim);
    let mean = s.op2(136, s.t_f32, ss_tot, hd_f);
    let mean_eps = s.op2(129, s.t_f32, mean, eps);
    let inv = s.glsl1(32, mean_eps); // InverseSqrt

    // Loop 2: dst[base + j] = src[base + j] * inv * w[j]
    s.store_var(var_j, s.c_u0);
    let l2_hdr = s.b.id();
    let l2_body = s.b.id();
    let l2_cont = s.b.id();
    let l2_end = s.b.id();
    SpvBuilder::push_inst(&mut s.b.code, 249, &[l2_hdr]);
    s.label(l2_hdr);
    let j = s.load_var_u32(var_j);
    let cmp2 = s.op2(176, s.t_bool, j, head_dim);
    SpvBuilder::push_inst(&mut s.b.code, 246, &[l2_end, l2_cont, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[cmp2, l2_body, l2_end]);
    s.label(l2_body);
    let idx2 = s.op2(128, s.t_u32, base, j);
    let x2 = s.load_buf(0, idx2);
    let w2 = s.load_buf(1, j);
    let t1 = s.op2(133, s.t_f32, x2, inv);
    let t2 = s.op2(133, s.t_f32, t1, w2);
    s.store_buf(2, idx2, t2);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[l2_cont]);
    s.label(l2_cont);
    let j_next = s.op2(128, s.t_u32, j, c_u1);
    s.store_var(var_j, j_next);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[l2_hdr]);
    s.label(l2_end);
    s.finish_main()
}

/// Emit SPIR-V 1.0 scaled vector-add shader: `dst[i] += src[i] * scale`.
/// Bindings: `0: dst`, `1: src`. Push constants: `pc0=n, pc1=scale_bits`.
pub fn emit_vec_add_spirv() -> Vec<u32> {
    let mut s = SpvF32Shader::new(64);
    s.begin_main();
    let i = s.load_gid_x();
    let n = s.load_pc_u32(0);
    let scale = s.load_pc_f32(1);
    s.guard_oob_return(i, n);
    let d = s.load_buf(0, i);
    let x = s.load_buf(1, i);
    let sx = s.op2(133, s.t_f32, x, scale);
    let out = s.op2(129, s.t_f32, d, sx);
    s.store_buf(0, i, out);
    s.finish_main()
}

/// Emit SPIR-V 1.0 in-place RoPE shader (supports both NeoX split-half and interleaved layouts).
/// Bindings: `0: vec`, `1: inv_freqs`.
/// Push constants: `pc0=n_heads, pc1=head_dim, pc2=half, pc3=pos, pc4=neox_flag`.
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
    let total = s.op2(132, s.t_u32, n_heads, half);
    s.guard_oob_return(idx, total);

    let h = s.op2(134, s.t_u32, idx, half); // OpUDiv
    let i = s.op2(137, s.t_u32, idx, half); // OpUMod
    let base = s.op2(132, s.t_u32, h, head_dim);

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

/// Emit SPIR-V 1.0 KV-cache write shader: copies `k_in`/`v_in` into layer `k_cache`/`v_cache` at `dst_off`.
/// Bindings: `0: k_in`, `1: v_in`, `2: k_cache`, `3: v_cache`. Push constants: `pc0=kv_dim, pc1=dst_off`.
pub fn emit_kv_write_spirv() -> Vec<u32> {
    let mut s = SpvF32Shader::new(64);
    s.begin_main();
    let i = s.load_gid_x();
    let kv_dim = s.load_pc_u32(0);
    let dst_off = s.load_pc_u32(1);
    s.guard_oob_return(i, kv_dim);
    let dst = s.op2(128, s.t_u32, dst_off, i);
    let kv = s.load_buf(0, i);
    let vv = s.load_buf(1, i);
    s.store_buf(2, dst, kv);
    s.store_buf(3, dst, vv);
    s.finish_main()
}

/// Emit SPIR-V 1.0 Causal GQA Attention shader using Online FlashAttention single-pass softmax.
/// Bindings: `0: q`, `1: k_cache`, `2: v_cache`, `3: attn_out`.
/// Push constants: `pc0=n_heads, pc1=head_dim, pc2=kv_dim, pc3=kv_group, pc4=t_start, pc5=seq_len, pc6=attn_scale_bits, pc7=softcap_bits`.
pub fn emit_gqa_attn_spirv() -> Vec<u32> {
    let mut s = SpvF32Shader::new(64);
    let c_u1 = s.const_u32(1);
    let c_f0 = s.const_f32(0.0);
    let c_f1 = s.const_f32(1.0);
    let c_neg_big = s.const_f32(-1.0e20);
    s.begin_main();
    let var_d = s.fn_var_u32();
    let var_t = s.fn_var_u32();
    let var_dot = s.fn_var_f32();
    let var_max = s.fn_var_f32();
    let var_sum = s.fn_var_f32();
    let var_score = s.fn_var_f32();

    let h = s.load_gid_x();
    let n_heads = s.load_pc_u32(0);
    let head_dim = s.load_pc_u32(1);
    let kv_dim = s.load_pc_u32(2);
    let kv_group = s.load_pc_u32(3);
    let t_start = s.load_pc_u32(4);
    let seq_len = s.load_pc_u32(5);
    let attn_scale = s.load_pc_f32(6);
    let softcap = s.load_pc_f32(7);
    s.guard_oob_return(h, n_heads);

    let q_off = s.op2(132, s.t_u32, h, head_dim);
    let kv_h = s.op2(134, s.t_u32, h, kv_group);
    let kv_h_off = s.op2(132, s.t_u32, kv_h, head_dim);

    // Zero attn_out[q_off..q_off+head_dim]
    s.store_var(var_d, s.c_u0);
    let z_hdr = s.b.id();
    let z_body = s.b.id();
    let z_cont = s.b.id();
    let z_end = s.b.id();
    SpvBuilder::push_inst(&mut s.b.code, 249, &[z_hdr]);
    s.label(z_hdr);
    let d0 = s.load_var_u32(var_d);
    let cmp_z = s.op2(176, s.t_bool, d0, head_dim);
    SpvBuilder::push_inst(&mut s.b.code, 246, &[z_end, z_cont, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[cmp_z, z_body, z_end]);
    s.label(z_body);
    let zi = s.op2(128, s.t_u32, q_off, d0);
    s.store_buf(3, zi, c_f0);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[z_cont]);
    s.label(z_cont);
    let d0_n = s.op2(128, s.t_u32, d0, c_u1);
    s.store_var(var_d, d0_n);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[z_hdr]);
    s.label(z_end);

    s.store_var(var_max, c_neg_big);
    s.store_var(var_sum, c_f0);
    s.store_var(var_t, t_start);

    // Outer loop over t = t_start..seq_len
    let t_hdr = s.b.id();
    let t_body = s.b.id();
    let t_cont = s.b.id();
    let t_end = s.b.id();
    SpvBuilder::push_inst(&mut s.b.code, 249, &[t_hdr]);
    s.label(t_hdr);
    let t = s.load_var_u32(var_t);
    let cmp_t = s.op2(176, s.t_bool, t, seq_len);
    SpvBuilder::push_inst(&mut s.b.code, 246, &[t_end, t_cont, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[cmp_t, t_body, t_end]);
    s.label(t_body);

    let t_kv = s.op2(132, s.t_u32, t, kv_dim);
    let kv_base = s.op2(128, s.t_u32, t_kv, kv_h_off);

    // Dot product Q . K_t
    s.store_var(var_dot, c_f0);
    s.store_var(var_d, s.c_u0);
    let k_hdr = s.b.id();
    let k_body = s.b.id();
    let k_cont = s.b.id();
    let k_end = s.b.id();
    SpvBuilder::push_inst(&mut s.b.code, 249, &[k_hdr]);
    s.label(k_hdr);
    let dk = s.load_var_u32(var_d);
    let cmp_k = s.op2(176, s.t_bool, dk, head_dim);
    SpvBuilder::push_inst(&mut s.b.code, 246, &[k_end, k_cont, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[cmp_k, k_body, k_end]);
    s.label(k_body);
    let qi = s.op2(128, s.t_u32, q_off, dk);
    let ki = s.op2(128, s.t_u32, kv_base, dk);
    let qv = s.load_buf(0, qi);
    let kv = s.load_buf(1, ki);
    let prod = s.op2(133, s.t_f32, qv, kv);
    let dot_old = s.load_var_f32(var_dot);
    let dot_new = s.op2(129, s.t_f32, dot_old, prod);
    s.store_var(var_dot, dot_new);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[k_cont]);
    s.label(k_cont);
    let dk_n = s.op2(128, s.t_u32, dk, c_u1);
    s.store_var(var_d, dk_n);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[k_hdr]);
    s.label(k_end);

    let dot_val = s.load_var_f32(var_dot);
    let sc0 = s.op2(133, s.t_f32, dot_val, attn_scale);
    s.store_var(var_score, sc0);

    // Optional attn_logit_softcap
    let has_cap = s.op2(186, s.t_bool, softcap, c_f0); // OpFOrdGreaterThan
    let cap_then = s.b.id();
    let cap_merge = s.b.id();
    SpvBuilder::push_inst(&mut s.b.code, 247, &[cap_merge, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[has_cap, cap_then, cap_merge]);
    s.label(cap_then);
    let sc_div = s.op2(136, s.t_f32, sc0, softcap);
    let sc_th = s.glsl1(21, sc_div); // Tanh
    let sc_cap = s.op2(133, s.t_f32, softcap, sc_th);
    s.store_var(var_score, sc_cap);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[cap_merge]);
    s.label(cap_merge);

    let score = s.load_var_f32(var_score);
    let old_max = s.load_var_f32(var_max);
    let new_max = s.glsl2(40, old_max, score); // FMax
    let d_old = s.op2(131, s.t_f32, old_max, new_max);
    let d_cur = s.op2(131, s.t_f32, score, new_max);
    let alpha = s.glsl1(27, d_old); // Exp
    let p_val = s.glsl1(27, d_cur); // Exp
    let old_sum = s.load_var_f32(var_sum);
    let scaled_sum = s.op2(133, s.t_f32, old_sum, alpha);
    let new_sum = s.op2(129, s.t_f32, scaled_sum, p_val);
    s.store_var(var_max, new_max);
    s.store_var(var_sum, new_sum);

    // Accumulate attn_out[d] = attn_out[d] * alpha + p * v_cache[kv_base + d]
    s.store_var(var_d, s.c_u0);
    let v_hdr = s.b.id();
    let v_body = s.b.id();
    let v_cont = s.b.id();
    let v_end = s.b.id();
    SpvBuilder::push_inst(&mut s.b.code, 249, &[v_hdr]);
    s.label(v_hdr);
    let dv = s.load_var_u32(var_d);
    let cmp_v = s.op2(176, s.t_bool, dv, head_dim);
    SpvBuilder::push_inst(&mut s.b.code, 246, &[v_end, v_cont, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[cmp_v, v_body, v_end]);
    s.label(v_body);
    let oi = s.op2(128, s.t_u32, q_off, dv);
    let vi = s.op2(128, s.t_u32, kv_base, dv);
    let o_old = s.load_buf(3, oi);
    let v_val = s.load_buf(2, vi);
    let o_sc = s.op2(133, s.t_f32, o_old, alpha);
    let pv = s.op2(133, s.t_f32, p_val, v_val);
    let o_new = s.op2(129, s.t_f32, o_sc, pv);
    s.store_buf(3, oi, o_new);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[v_cont]);
    s.label(v_cont);
    let dv_n = s.op2(128, s.t_u32, dv, c_u1);
    s.store_var(var_d, dv_n);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[v_hdr]);
    s.label(v_end);

    SpvBuilder::push_inst(&mut s.b.code, 249, &[t_cont]);
    s.label(t_cont);
    let t_n = s.op2(128, s.t_u32, t, c_u1);
    s.store_var(var_t, t_n);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[t_hdr]);
    s.label(t_end);

    // Final normalization: attn_out[d] *= 1.0 / sum_exp
    let sum_tot = s.load_var_f32(var_sum);
    let inv_sum = s.op2(136, s.t_f32, c_f1, sum_tot);
    s.store_var(var_d, s.c_u0);
    let n_hdr = s.b.id();
    let n_body = s.b.id();
    let n_cont = s.b.id();
    let n_end = s.b.id();
    SpvBuilder::push_inst(&mut s.b.code, 249, &[n_hdr]);
    s.label(n_hdr);
    let dn = s.load_var_u32(var_d);
    let cmp_n = s.op2(176, s.t_bool, dn, head_dim);
    SpvBuilder::push_inst(&mut s.b.code, 246, &[n_end, n_cont, 0]);
    SpvBuilder::push_inst(&mut s.b.code, 250, &[cmp_n, n_body, n_end]);
    s.label(n_body);
    let oi2 = s.op2(128, s.t_u32, q_off, dn);
    let ov = s.load_buf(3, oi2);
    let on = s.op2(133, s.t_f32, ov, inv_sum);
    s.store_buf(3, oi2, on);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[n_cont]);
    s.label(n_cont);
    let dn_n = s.op2(128, s.t_u32, dn, c_u1);
    s.store_var(var_d, dn_n);
    SpvBuilder::push_inst(&mut s.b.code, 249, &[n_hdr]);
    s.label(n_end);

    s.finish_main()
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
                let pc = [mat.rows as u32, mat.cols_pad as u32, mat.bpr as u32, 0u32, 0, 0, 0, 0, 0, 0];
                (self.fns.cmd_push_consts)(
                    self.cmd_buf,
                    self.pipe_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    VK_PC_BYTES,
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
        w_gate: VkLayerMat,
        w_up: VkLayerMat,
        ffn_sub_norm_ds: Option<VkDescriptorSet>,
        w_down: VkLayerMat,
        post_ffn_norm_ds: Option<VkDescriptorSet>,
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
        pipe_rmsnorm: VkPipeline,
        pipe_vec_add: VkPipeline,
        pipe_rope: VkPipeline,
        pipe_kv_write: VkPipeline,
        pipe_gqa_attn: VkPipeline,
        pipe_ffn_act: VkPipeline,
        pipe_logit_post: VkPipeline,
        cmd_pool: VkCommandPool,
        cmd_buf: VkCommandBuffer,
        fns: VkFns,
        pub info: VulkanDeviceInfo,
        quant_label: &'static str,
        vram_bytes: usize,
        max_seq: usize,
        tokens: Vec<u32>,
        // Scratch & persistent GPU buffers (all freed cleanly on Drop)
        buf_x: HostBuffer,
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
        param_bufs: Vec<HostBuffer>,
        // Shared operator descriptor sets
        ds_res_proj: VkDescriptorSet,
        ds_res_xn: VkDescriptorSet,
        ds_ffn_act: VkDescriptorSet,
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
            for (li, l) in model.layers.iter().enumerate() {
                if matches!(l.ffn, LayerFfn::Moe(_)) {
                    return Err(format!(
                        "layer {li} is Sparse MoE (Vulkan full-model GPU supports dense Transformers; use CPU fallback)"
                    ));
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
                    binding_count: 4,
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

                let pipe_matvec = build_pipe(emit_matvec_spirv(use_q4), "matvec")?;
                let pipe_rmsnorm = build_pipe(emit_rmsnorm_spirv(), "rmsnorm")?;
                let pipe_vec_add = build_pipe(emit_vec_add_spirv(), "vec_add")?;
                let pipe_rope = build_pipe(emit_rope_spirv(), "rope")?;
                let pipe_kv_write = build_pipe(emit_kv_write_spirv(), "kv_write")?;
                let pipe_gqa_attn = build_pipe(emit_gqa_attn_spirv(), "gqa_attn")?;
                let pipe_ffn_act = build_pipe(emit_ffn_act_mul_spirv(), "ffn_act")?;
                let pipe_logit_post = build_pipe(emit_logit_post_spirv(), "logit_post")?;

                let n_layers = model.layers.len();
                let max_sets = (n_layers * 28 + 64) as u32;
                let pool_sz = VkDescriptorPoolSize {
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: max_sets * 4,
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
                let buf_x = alloc_zeroed_f32(cfg.d_model, &mut vram_bytes)?;
                let buf_xn = alloc_zeroed_f32(cfg.d_model, &mut vram_bytes)?;
                let buf_q = alloc_zeroed_f32(cfg.q_dim, &mut vram_bytes)?;
                let buf_k = alloc_zeroed_f32(kv_dim, &mut vram_bytes)?;
                let buf_v = alloc_zeroed_f32(kv_dim, &mut vram_bytes)?;
                let buf_attn = alloc_zeroed_f32(cfg.q_dim, &mut vram_bytes)?;
                let buf_attn_n = alloc_zeroed_f32(cfg.q_dim, &mut vram_bytes)?;
                let buf_proj = alloc_zeroed_f32(cfg.d_model, &mut vram_bytes)?;
                let buf_gate = alloc_zeroed_f32(cfg.d_ff, &mut vram_bytes)?;
                let buf_up = alloc_zeroed_f32(cfg.d_ff, &mut vram_bytes)?;
                let buf_ff_n = alloc_zeroed_f32(cfg.d_ff, &mut vram_bytes)?;
                let buf_logits = alloc_zeroed_f32(cfg.vocab_size, &mut vram_bytes)?;

                let bind_4 = |b0: &HostBuffer, b1: &HostBuffer, b2: &HostBuffer, b3: &HostBuffer| -> Result<VkDescriptorSet, String> {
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
                    ];
                    let writes = [0u32, 1, 2, 3].map(|bi| VkWriteDescriptorSet {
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
                    (fns.update_desc_sets)(device, 4, writes.as_ptr(), 0, ptr::null());
                    Ok(ds)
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

                let ds_res_proj = bind_4(&buf_x, &buf_proj, &buf_x, &buf_x)?;
                let ds_res_xn = bind_4(&buf_x, &buf_xn, &buf_x, &buf_x)?;
                let ds_ffn_act = bind_4(&buf_gate, &buf_up, &buf_gate, &buf_gate)?;
                let ds_out_norm = bind_4(&buf_x, &param_bufs[out_norm_idx], &buf_xn, &buf_x)?;
                let ds_logit_post = bind_4(&buf_logits, &buf_logits, &buf_logits, &buf_logits)?;

                let mut tmp_q8_qs: Vec<u32> = Vec::new();
                let mut tmp_q8_sc: Vec<f32> = Vec::new();
                let mut tmp_q4_qs: Vec<u32> = Vec::new();
                let mut tmp_q4_sc: Vec<f32> = Vec::new();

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
                    })
                };

                let mut layers = Vec::with_capacity(n_layers);
                for blk in &model.layers {
                    let df = blk.dense_ffn().ok_or_else(|| "expected dense FFN".to_string())?;
                    let attn_norm_ds = if let Some(w) = &blk.attn_norm {
                        let wi = upload_f32(w, &mut param_bufs, &mut vram_bytes)?;
                        Some(bind_4(&buf_x, &param_bufs[wi], &buf_xn, &buf_x)?)
                    } else {
                        None
                    };
                    let attn_in = if attn_norm_ds.is_some() { &buf_xn } else { &buf_x };

                    let (r, cols_pad) = blk.wq.export_q8_32_range(0, blk.wq.rows(), &mut tmp_q8_qs, &mut tmp_q8_sc);
                    let wq = upload_q8_mat(r, cols_pad, &tmp_q8_qs, &tmp_q8_sc, attn_in, &buf_q, 0, &mut vram_bytes)?;
                    let (r, cols_pad) = blk.wk.export_q8_32_range(0, blk.wk.rows(), &mut tmp_q8_qs, &mut tmp_q8_sc);
                    let wk = upload_q8_mat(r, cols_pad, &tmp_q8_qs, &tmp_q8_sc, attn_in, &buf_k, 0, &mut vram_bytes)?;
                    let (r, cols_pad) = blk.wv.export_q8_32_range(0, blk.wv.rows(), &mut tmp_q8_qs, &mut tmp_q8_sc);
                    let wv = upload_q8_mat(r, cols_pad, &tmp_q8_qs, &tmp_q8_sc, attn_in, &buf_v, 0, &mut vram_bytes)?;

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
                    let (r, cols_pad) = blk.wo.export_q8_32_range(0, blk.wo.rows(), &mut tmp_q8_qs, &mut tmp_q8_sc);
                    let wo = upload_q8_mat(r, cols_pad, &tmp_q8_qs, &tmp_q8_sc, wo_in, &buf_proj, 0, &mut vram_bytes)?;

                    let post_attn_norm_ds = if let Some(pn) = &blk.post_attn_norm {
                        let pi = upload_f32(pn, &mut param_bufs, &mut vram_bytes)?;
                        Some(bind_4(&buf_proj, &param_bufs[pi], &buf_xn, &buf_proj)?)
                    } else {
                        None
                    };
                    let ffn_norm_ds = if let Some(fnm) = &blk.ffn_norm {
                        let fi = upload_f32(fnm, &mut param_bufs, &mut vram_bytes)?;
                        Some(bind_4(&buf_x, &param_bufs[fi], &buf_xn, &buf_x)?)
                    } else {
                        None
                    };
                    let ffn_in = if ffn_norm_ds.is_some() { &buf_xn } else { &buf_x };

                    let (r, cols_pad) = df.w_gate.export_q8_32_range(0, df.w_gate.rows(), &mut tmp_q8_qs, &mut tmp_q8_sc);
                    let w_gate = upload_q8_mat(r, cols_pad, &tmp_q8_qs, &tmp_q8_sc, ffn_in, &buf_gate, 0, &mut vram_bytes)?;
                    let (r, cols_pad) = df.w_up.export_q8_32_range(0, df.w_up.rows(), &mut tmp_q8_qs, &mut tmp_q8_sc);
                    let w_up = upload_q8_mat(r, cols_pad, &tmp_q8_qs, &tmp_q8_sc, ffn_in, &buf_up, 0, &mut vram_bytes)?;

                    let ffn_sub_norm_ds = if let Some(sub) = &blk.ffn_sub_norm {
                        let si = upload_f32(sub, &mut param_bufs, &mut vram_bytes)?;
                        Some(bind_4(&buf_gate, &param_bufs[si], &buf_ff_n, &buf_gate)?)
                    } else {
                        None
                    };
                    let down_in = if ffn_sub_norm_ds.is_some() { &buf_ff_n } else { &buf_gate };
                    let (r, cols_pad) = df.w_down.export_q8_32_range(0, df.w_down.rows(), &mut tmp_q8_qs, &mut tmp_q8_sc);
                    let w_down = upload_q8_mat(r, cols_pad, &tmp_q8_qs, &tmp_q8_sc, down_in, &buf_proj, 0, &mut vram_bytes)?;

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
                        w_gate,
                        w_up,
                        ffn_sub_norm_ds,
                        w_down,
                        post_ffn_norm_ds,
                        is_local_swa: blk.is_local_swa,
                        skip_rope: blk.skip_rope,
                    });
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
                    pipe_rmsnorm,
                    pipe_vec_add,
                    pipe_rope,
                    pipe_kv_write,
                    pipe_gqa_attn,
                    pipe_ffn_act,
                    pipe_logit_post,
                    cmd_pool,
                    cmd_buf,
                    fns,
                    info,
                    quant_label: if use_q4 { "Q4_32" } else { "Q8_32" },
                    vram_bytes,
                    max_seq,
                    tokens: Vec::new(),
                    buf_x,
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
                    param_bufs,
                    ds_res_proj,
                    ds_res_xn,
                    ds_ffn_act,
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
        unsafe fn dispatch(&self, pipe: VkPipeline, ds: VkDescriptorSet, pc: &[u32; VK_PC_WORDS], threads: u32) {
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
            (self.fns.cmd_dispatch)(self.cmd_buf, threads.div_ceil(64).max(1), 1, 1);
        }

        #[inline]
        unsafe fn dispatch_mat(&self, mat: &VkLayerMat) {
            let pc = [mat.rows, mat.cols_pad, mat.bpr, mat.y_off, 0, 0, 0, 0, 0, 0];
            self.dispatch(self.pipe_matvec, mat.desc_set, &pc, mat.rows);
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
            use crate::gguf::f16_to_f32;
            use crate::gguf_model::{EmbeddingTable, FfnActivation};

            if pos >= self.max_seq {
                return Err(format!(
                    "Vulkan KV cache capacity exceeded (pos={pos}, max_seq={})",
                    self.max_seq
                ));
            }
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

            // Write 1 token embedding row directly into mapped GPU `buf_x` (~2 us)
            let tid = (token_id as usize).min(cfg.vocab_size - 1);
            unsafe {
                let x_dst = std::slice::from_raw_parts_mut(self.buf_x.mapped as *mut f32, d);
                match &model.token_embd {
                    EmbeddingTable::F16(v) => {
                        let row = &v[tid * d..(tid + 1) * d];
                        for i in 0..d {
                            x_dst[i] = f16_to_f32(row[i]);
                        }
                    }
                    EmbeddingTable::Q8(q) => q.dequant_row(tid, x_dst),
                }
                if cfg.embed_scale != 1.0 {
                    let s = cfg.embed_scale;
                    for v in x_dst.iter_mut() {
                        *v *= s;
                    }
                }
            }
            if pos < self.tokens.len() {
                self.tokens[pos] = token_id;
                self.tokens.truncate(pos + 1);
            } else {
                self.tokens.push(token_id);
            }
            let seq_len = pos + 1;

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

                for layer in &self.layers {
                    if let Some(ds) = layer.attn_norm_ds {
                        let pc = [1u32, d as u32, eps_u, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_rmsnorm, ds, &pc, 1);
                        self.barrier();
                    }

                    // Q, K, V concurrent projections (no barrier between independent outputs)
                    self.dispatch_mat(&layer.wq);
                    self.dispatch_mat(&layer.wk);
                    self.dispatch_mat(&layer.wv);
                    self.barrier();

                    let mut bias_any = false;
                    if let Some(ds) = layer.q_bias_ds {
                        let pc = [q_dim as u32, one_u, 0, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, ds, &pc, q_dim as u32);
                        bias_any = true;
                    }
                    if let Some(ds) = layer.k_bias_ds {
                        let pc = [kv_dim as u32, one_u, 0, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, ds, &pc, kv_dim as u32);
                        bias_any = true;
                    }
                    if let Some(ds) = layer.v_bias_ds {
                        let pc = [kv_dim as u32, one_u, 0, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, ds, &pc, kv_dim as u32);
                        bias_any = true;
                    }
                    if bias_any {
                        self.barrier();
                    }

                    let mut qkn_any = false;
                    if let Some((ds, nh, hd)) = layer.q_norm_ds {
                        let pc = [nh, hd, eps_u, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_rmsnorm, ds, &pc, nh);
                        qkn_any = true;
                    }
                    if let Some((ds, nh, hd)) = layer.k_norm_ds {
                        let pc = [nh, hd, eps_u, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_rmsnorm, ds, &pc, nh);
                        qkn_any = true;
                    }
                    if qkn_any {
                        self.barrier();
                    }

                    if !layer.skip_rope {
                        let pc_q = [cfg.n_heads as u32, head_dim as u32, half, pos as u32, neox_u, 0, 0, 0, 0, 0];
                        let pc_k = [cfg.n_kv_heads as u32, head_dim as u32, half, pos as u32, neox_u, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_rope, layer.rope_q_ds, &pc_q, (cfg.n_heads as u32) * half);
                        self.dispatch(self.pipe_rope, layer.rope_k_ds, &pc_k, (cfg.n_kv_heads as u32) * half);
                        self.barrier();
                    }

                    // Write K & V into GPU KV cache at `pos`
                    let pc_kv = [kv_dim as u32, (pos * kv_dim) as u32, 0, 0, 0, 0, 0, 0, 0, 0];
                    self.dispatch(self.pipe_kv_write, layer.kv_write_ds, &pc_kv, kv_dim as u32);
                    self.barrier();

                    // Online FlashAttention Causal GQA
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
                        0,
                        0,
                    ];
                    self.dispatch(self.pipe_gqa_attn, layer.gqa_ds, &pc_attn, cfg.n_heads as u32);
                    self.barrier();

                    if let Some(ds) = layer.attn_sub_norm_ds {
                        let pc = [1u32, q_dim as u32, eps_u, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_rmsnorm, ds, &pc, 1);
                        self.barrier();
                    }
                    self.dispatch_mat(&layer.wo);
                    self.barrier();

                    if let Some(ds) = layer.post_attn_norm_ds {
                        let pc = [1u32, d as u32, eps_u, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_rmsnorm, ds, &pc, 1);
                        self.barrier();
                        let pc_add = [d as u32, rs_u, 0, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, self.ds_res_xn, &pc_add, d as u32);
                        self.barrier();
                    } else {
                        let pc_add = [d as u32, rs_u, 0, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, self.ds_res_proj, &pc_add, d as u32);
                        self.barrier();
                    }

                    if let Some(ds) = layer.ffn_norm_ds {
                        let pc = [1u32, d as u32, eps_u, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_rmsnorm, ds, &pc, 1);
                        self.barrier();
                    }

                    // Gate + Up concurrent projections
                    self.dispatch_mat(&layer.w_gate);
                    self.dispatch_mat(&layer.w_up);
                    self.barrier();

                    let pc_act = [cfg.d_ff as u32, act_mode, 0, 0, 0, 0, 0, 0, 0, 0];
                    self.dispatch(self.pipe_ffn_act, self.ds_ffn_act, &pc_act, cfg.d_ff as u32);
                    self.barrier();

                    if let Some(ds) = layer.ffn_sub_norm_ds {
                        let pc = [1u32, cfg.d_ff as u32, eps_u, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_rmsnorm, ds, &pc, 1);
                        self.barrier();
                    }
                    self.dispatch_mat(&layer.w_down);
                    self.barrier();

                    if let Some(ds) = layer.post_ffn_norm_ds {
                        let pc = [1u32, d as u32, eps_u, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_rmsnorm, ds, &pc, 1);
                        self.barrier();
                        let pc_add = [d as u32, rs_u, 0, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, self.ds_res_xn, &pc_add, d as u32);
                        self.barrier();
                    } else {
                        let pc_add = [d as u32, rs_u, 0, 0, 0, 0, 0, 0, 0, 0];
                        self.dispatch(self.pipe_vec_add, self.ds_res_proj, &pc_add, d as u32);
                        self.barrier();
                    }
                }

                if compute_logits {
                    let pc_on = [1u32, d as u32, eps_u, 0, 0, 0, 0, 0, 0, 0];
                    self.dispatch(self.pipe_rmsnorm, self.ds_out_norm, &pc_on, 1);
                    self.barrier();

                    for chunk in &self.lm_head_chunks {
                        self.dispatch_mat(chunk);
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

                if compute_logits {
                    let n = logits_out.len().min(cfg.vocab_size);
                    ptr::copy_nonoverlapping(self.buf_logits.mapped, logits_out.as_mut_ptr() as *mut u8, n * 4);
                }
            }
            Ok(())
        }

        /// Incrementally prefill `prompt_ids` on GPU reusing any matching cached prefix in VRAM!
        pub fn prefill_incremental(
            &mut self,
            model: &crate::gguf_model::GgufBitnetModel,
            prompt_ids: &[u32],
            logits_out: &mut [f32],
        ) -> Result<(usize, usize), String> {
            if prompt_ids.is_empty() {
                return Ok((0, 0));
            }
            let max_reuse = prompt_ids.len().saturating_sub(1);
            let reuse = self.common_prefix_len(prompt_ids).min(max_reuse);
            self.truncate_kv(reuse);
            let new_slice = &prompt_ids[reuse..];
            for (off, &tid) in new_slice.iter().enumerate() {
                let pos = reuse + off;
                let is_last = pos + 1 == prompt_ids.len();
                self.forward_token(model, tid, pos, is_last, logits_out)?;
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
                    free_mat(&l.w_gate);
                    free_mat(&l.w_up);
                    free_mat(&l.w_down);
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
                ] {
                    free_hb(hb);
                }
                (self.fns.destroy_cmd_pool)(self.device, self.cmd_pool, ptr::null());
                (self.fns.destroy_desc_pool)(self.device, self.desc_pool, ptr::null());
                for pipe in [
                    self.pipe_matvec,
                    self.pipe_rmsnorm,
                    self.pipe_vec_add,
                    self.pipe_rope,
                    self.pipe_kv_write,
                    self.pipe_gqa_attn,
                    self.pipe_ffn_act,
                    self.pipe_logit_post,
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
        verify_spirv_stream("rmsnorm", &emit_rmsnorm_spirv());
        verify_spirv_stream("vec_add", &emit_vec_add_spirv());
        verify_spirv_stream("rope", &emit_rope_spirv());
        verify_spirv_stream("kv_write", &emit_kv_write_spirv());
        verify_spirv_stream("gqa_attn", &emit_gqa_attn_spirv());
        verify_spirv_stream("ffn_act_mul", &emit_ffn_act_mul_spirv());
        verify_spirv_stream("logit_post", &emit_logit_post_spirv());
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
}
