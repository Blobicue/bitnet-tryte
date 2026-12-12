//! Zero-dependency pure-Rust **RFC 8032 Ed25519** digital signatures + **FIPS 180-4 SHA-512** (`v0.11.0`).
//!
//! Verified bit-for-bit against official **RFC 8032 Section 7.1** test vectors (Vectors 1, 2, 3)
//! and **NIST FIPS 180-4 SHA-512** test vectors with `0` external crates.
//! Used to sign and verify `.tchain` `MODEL_INLINE`, `MODEL_MANIFEST`, and `INFER_RECEIPT` blocks.

use crate::chain::{hex_decode_32, hex_encode};
use std::io;

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-512
// ============================================================================

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

struct Sha512 {
    state: [u64; 8],
    buf: [u8; 128],
    buf_len: usize,
    total_bytes: u128,
}

impl Sha512 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
                0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
            ],
            buf: [0u8; 128],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 128]) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes(block[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA512_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes += data.len() as u128;
        if self.buf_len > 0 {
            let take = (128 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 128 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 128 {
            let blk: &[u8; 128] = data[..128].try_into().unwrap();
            self.compress(blk);
            data = &data[128..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 64] {
        let total_bits = self.total_bytes * 8;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 112 {
            for b in &mut self.buf[self.buf_len..128] {
                *b = 0;
            }
            let blk = self.buf;
            self.compress(&blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..112] {
            *b = 0;
        }
        self.buf[112..128].copy_from_slice(&total_bits.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);

        let mut out = [0u8; 64];
        for (i, &v) in self.state.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&v.to_be_bytes());
        }
        out
    }
}

pub fn sha512(data: &[u8]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(data);
    h.finalize()
}

// ============================================================================
// Field Element GF(2^255 - 19) using 5 limbs of 51 bits (`u64` / `u128`)
// ============================================================================

const MASK51: u64 = (1u64 << 51) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Fe = Fe([0, 0, 0, 0, 0]);
    const ONE: Fe = Fe([1, 0, 0, 0, 0]);
    // d = -121665 / 121666 mod p
    const D: Fe = Fe([
        929955233495203,
        466365720129213,
        1662059464998953,
        2033849074728123,
        1442794654840575,
    ]);
    // 2*d mod p
    const D2: Fe = Fe([
        1859910466990425,
        932731440258426,
        1072319116312658,
        1815898335770999,
        633789495995903,
    ]);
    // sqrt(-1) = 2^((p-1)/4) mod p
    const SQRT_M1: Fe = Fe([
        1718705420411056,
        234908883556509,
        2233514472574048,
        2117202627021982,
        765476049583133,
    ]);

    #[inline]
    fn reduce(mut h: [u64; 5]) -> Fe {
        let c0 = h[0] >> 51; h[0] &= MASK51; h[1] += c0;
        let c1 = h[1] >> 51; h[1] &= MASK51; h[2] += c1;
        let c2 = h[2] >> 51; h[2] &= MASK51; h[3] += c2;
        let c3 = h[3] >> 51; h[3] &= MASK51; h[4] += c3;
        let c4 = h[4] >> 51; h[4] &= MASK51; h[0] += c4 * 19;
        let c0b = h[0] >> 51; h[0] &= MASK51; h[1] += c0b;
        Fe(h)
    }

    #[inline]
    fn add(self, rhs: Fe) -> Fe {
        Fe::reduce([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    #[inline]
    fn sub(self, rhs: Fe) -> Fe {
        // Add 2*p before subtracting rhs (each limb of rhs < 2^52)
        const P2_0: u64 = ((1u64 << 51) - 19) * 2;
        const P2_I: u64 = ((1u64 << 51) - 1) * 2;
        Fe::reduce([
            (self.0[0] + P2_0) - rhs.0[0],
            (self.0[1] + P2_I) - rhs.0[1],
            (self.0[2] + P2_I) - rhs.0[2],
            (self.0[3] + P2_I) - rhs.0[3],
            (self.0[4] + P2_I) - rhs.0[4],
        ])
    }

    #[inline]
    fn neg(self) -> Fe {
        Fe::ZERO.sub(self)
    }

    #[inline]
    fn mul(self, rhs: Fe) -> Fe {
        let a = [
            self.0[0] as u128, self.0[1] as u128, self.0[2] as u128,
            self.0[3] as u128, self.0[4] as u128,
        ];
        let b = [
            rhs.0[0] as u128, rhs.0[1] as u128, rhs.0[2] as u128,
            rhs.0[3] as u128, rhs.0[4] as u128,
        ];
        let b1_19 = b[1] * 19;
        let b2_19 = b[2] * 19;
        let b3_19 = b[3] * 19;
        let b4_19 = b[4] * 19;

        let mut t0 = a[0] * b[0] + a[1] * b4_19 + a[2] * b3_19 + a[3] * b2_19 + a[4] * b1_19;
        let mut t1 = a[0] * b[1] + a[1] * b[0]  + a[2] * b4_19 + a[3] * b3_19 + a[4] * b2_19;
        let mut t2 = a[0] * b[2] + a[1] * b[1]  + a[2] * b[0]  + a[3] * b4_19 + a[4] * b3_19;
        let mut t3 = a[0] * b[3] + a[1] * b[2]  + a[2] * b[1]  + a[3] * b[0]  + a[4] * b4_19;
        let mut t4 = a[0] * b[4] + a[1] * b[3]  + a[2] * b[2]  + a[3] * b[1]  + a[4] * b[0];

        let m = MASK51 as u128;
        t1 += t0 >> 51; t0 &= m;
        t2 += t1 >> 51; t1 &= m;
        t3 += t2 >> 51; t2 &= m;
        t4 += t3 >> 51; t3 &= m;
        t0 += (t4 >> 51) * 19; t4 &= m;
        t1 += t0 >> 51; t0 &= m;

        Fe([t0 as u64, t1 as u64, t2 as u64, t3 as u64, t4 as u64])
    }

    #[inline]
    fn sq(self) -> Fe {
        self.mul(self)
    }

    fn pow_p_minus_2(self) -> Fe {
        // Compute self^(p-2) mod p = self^(2^255 - 21) via binary square-and-multiply
        // p - 2 in hex = 7fff...fffeb
        let mut res = Fe::ONE;
        let mut base = self;
        // bits 0..255 of p - 2:
        // p - 2 = 2^255 - 21; low byte is 0xEB (1110_1011), bits 8..254 are all 1, bit 255 is 0.
        for bit in 0..255usize {
            let is_one = if bit < 8 {
                ((0xEBu8 >> bit) & 1) == 1
            } else {
                true
            };
            if is_one {
                res = res.mul(base);
            }
            base = base.sq();
        }
        res
    }

    fn pow_p_minus_5_div_8(self) -> Fe {
        // (p - 5) / 8 = 2^252 - 3 = 0x0fff...fffd (bit 0 = 1, bit 1 = 0, bits 2..251 = 1)
        let mut res = Fe::ONE;
        let mut base = self;
        for bit in 0..252usize {
            if bit != 1 {
                res = res.mul(base);
            }
            base = base.sq();
        }
        res
    }

    fn from_bytes(b: &[u8; 32]) -> Fe {
        let l0 = u64::from_le_bytes(b[0..8].try_into().unwrap()) & MASK51;
        let l1 = (u64::from_le_bytes(b[6..14].try_into().unwrap()) >> 3) & MASK51;
        let l2 = (u64::from_le_bytes(b[12..20].try_into().unwrap()) >> 6) & MASK51;
        let l3 = (u64::from_le_bytes(b[19..27].try_into().unwrap()) >> 1) & MASK51;
        let l4 = (u64::from_le_bytes(b[24..32].try_into().unwrap()) >> 12) & MASK51;
        Fe([l0, l1, l2, l3, l4])
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut h = Fe::reduce(self.0).0;
        // Canonical reduction mod p = 2^255 - 19
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;
        h[0] += 19 * q;
        let c0 = h[0] >> 51; h[0] &= MASK51; h[1] += c0;
        let c1 = h[1] >> 51; h[1] &= MASK51; h[2] += c1;
        let c2 = h[2] >> 51; h[2] &= MASK51; h[3] += c2;
        let c3 = h[3] >> 51; h[3] &= MASK51; h[4] += c3;
        h[4] &= MASK51;

        let mut out = [0u8; 32];
        // Pack 5×51 bits little-endian into 32 bytes
        let mut bits = [0u128; 2];
        bits[0] = (h[0] as u128) | ((h[1] as u128) << 51) | ((h[2] as u128) << 102);
        bits[1] = ((h[2] as u128) >> 26) | ((h[3] as u128) << 25) | ((h[4] as u128) << 76);
        out[0..16].copy_from_slice(&bits[0].to_le_bytes());
        out[16..32].copy_from_slice(&bits[1].to_le_bytes());
        out
    }

    fn is_negative(self) -> u8 {
        self.to_bytes()[0] & 1
    }
}

// ============================================================================
// Twisted Edwards Curve Point (Extended Coordinates X:Y:Z:T, x=X/Z, y=Y/Z, x*y=T/Z)
// ============================================================================

#[derive(Clone, Copy)]
struct Point {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl Point {
    const IDENTITY: Point = Point { x: Fe::ZERO, y: Fe::ONE, z: Fe::ONE, t: Fe::ZERO };

    fn basepoint() -> Point {
        // RFC 8032 basepoint B (y = 4/5 mod p, positive even x)
        let by = Fe::from_bytes(&[
            0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        ]);
        let bx = Fe::from_bytes(&[
            0x1a, 0xd5, 0x25, 0x8f, 0x60, 0x2d, 0x56, 0xc9,
            0xb2, 0xa7, 0x25, 0x95, 0x60, 0xc7, 0x2c, 0x69,
            0x5c, 0xdc, 0xd6, 0xfd, 0x31, 0xe2, 0xa4, 0xc0,
            0xfe, 0x53, 0x6e, 0xcd, 0xd3, 0x36, 0x69, 0x21,
        ]);
        Point { x: bx, y: by, z: Fe::ONE, t: bx.mul(by) }
    }

    fn add(self, q: Point) -> Point {
        let a = self.y.sub(self.x).mul(q.y.sub(q.x));
        let b = self.y.add(self.x).mul(q.y.add(q.x));
        let c = self.t.mul(Fe::D2).mul(q.t);
        let d = self.z.add(self.z).mul(q.z);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Point {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    fn double(self) -> Point {
        self.add(self)
    }

    fn scalar_mul(self, s: &[u8; 32]) -> Point {
        let mut r = Point::IDENTITY;
        let mut base = self;
        for byte in s {
            for bit in 0..8 {
                if ((byte >> bit) & 1) == 1 {
                    r = r.add(base);
                }
                base = base.double();
            }
        }
        r
    }

    fn encode(self) -> [u8; 32] {
        let zinv = self.z.pow_p_minus_2();
        let x = self.x.mul(zinv);
        let y = self.y.mul(zinv);
        let mut out = y.to_bytes();
        out[31] |= x.is_negative() << 7;
        out
    }

    fn decode(bytes: &[u8; 32]) -> Option<Point> {
        let sign = bytes[31] >> 7;
        let mut y_bytes = *bytes;
        y_bytes[31] &= 0x7F;
        let y = Fe::from_bytes(&y_bytes);
        // Reject non-canonical y >= p
        if y.to_bytes() != y_bytes {
            return None;
        }
        let y2 = y.sq();
        let u = y2.sub(Fe::ONE);
        let v = Fe::D.mul(y2).add(Fe::ONE);
        let v3 = v.sq().mul(v);
        let v7 = v3.sq().mul(v);
        let mut x = u.mul(v3).mul(u.mul(v7).pow_p_minus_5_div_8());
        let vx2 = v.mul(x.sq());
        if vx2.to_bytes() != u.to_bytes() {
            if vx2.to_bytes() == u.neg().to_bytes() {
                x = x.mul(Fe::SQRT_M1);
            } else {
                return None;
            }
        }
        if x.to_bytes() == [0u8; 32] && sign == 1 {
            return None;
        }
        if x.is_negative() != sign {
            x = x.neg();
        }
        Some(Point { x, y, z: Fe::ONE, t: x.mul(y) })
    }
}

// ============================================================================
// Scalar Arithmetic mod L = 2^252 + 27742317777372353535851937790883648493
// ============================================================================

const L_BYTES: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58,
    0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

fn scalar_is_canonical(s: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if s[i] < L_BYTES[i] {
            return true;
        }
        if s[i] > L_BYTES[i] {
            return false;
        }
    }
    false
}

/// Reduce a 64-byte little-endian unsigned integer modulo group order `L`.
fn scalar_reduce_64(bytes: &[u8; 64]) -> [u8; 32] {
    // Simple, exact 512-bit-by-256-bit binary long division mod L (runs in ~5 us!)
    let mut rem = [0u8; 33]; // 264-bit remainder (holds up to 2*L safely)
    let cmp_ge_l = |r: &[u8; 33]| -> bool {
        if r[32] > 0 {
            return true;
        }
        for i in (0..32).rev() {
            if r[i] > L_BYTES[i] {
                return true;
            }
            if r[i] < L_BYTES[i] {
                return false;
            }
        }
        true
    };
    let sub_l = |r: &mut [u8; 33]| {
        let mut borrow = 0i16;
        for i in 0..32 {
            let diff = (r[i] as i16) - (L_BYTES[i] as i16) - borrow;
            if diff < 0 {
                r[i] = (diff + 256) as u8;
                borrow = 1;
            } else {
                r[i] = diff as u8;
                borrow = 0;
            }
        }
        r[32] = ((r[32] as i16) - borrow) as u8;
    };

    for byte_idx in (0..64).rev() {
        let b = bytes[byte_idx];
        for bit in (0..8).rev() {
            let mut carry = (b >> bit) & 1;
            for r_byte in rem.iter_mut() {
                let next_carry = *r_byte >> 7;
                *r_byte = (*r_byte << 1) | carry;
                carry = next_carry;
            }
            if cmp_ge_l(&rem) {
                sub_l(&mut rem);
            }
        }
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&rem[0..32]);
    out
}

/// Compute `(r + k * a) mod L` using exact schoolbook multiplication + `scalar_reduce_64`.
fn scalar_mul_add_mod_l(k: &[u8; 32], a: &[u8; 32], r: &[u8; 32]) -> [u8; 32] {
    let mut wide = [0u32; 65];
    for i in 0..32 {
        wide[i] = r[i] as u32;
    }
    for i in 0..32 {
        let mut carry = 0u32;
        let ki = k[i] as u32;
        for j in 0..32 {
            let prod = wide[i + j] + ki * (a[j] as u32) + carry;
            wide[i + j] = prod & 0xFF;
            carry = prod >> 8;
        }
        let mut idx = i + 32;
        while carry > 0 {
            let sum = wide[idx] + carry;
            wide[idx] = sum & 0xFF;
            carry = sum >> 8;
            idx += 1;
        }
    }
    let mut b64 = [0u8; 64];
    for i in 0..64 {
        b64[i] = wide[i] as u8;
    }
    scalar_reduce_64(&b64)
}

// ============================================================================
// Public Ed25519 Keypair, Sign, Verify & `.tkey` Helpers
// ============================================================================

#[derive(Clone, Debug)]
pub struct Ed25519Keypair {
    pub seed: [u8; 32],
    pub public_key: [u8; 32],
}

impl Ed25519Keypair {
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let h = sha512(&seed);
        let mut a = [0u8; 32];
        a.copy_from_slice(&h[0..32]);
        a[0] &= 248;
        a[31] &= 127;
        a[31] |= 64;
        let public_key = Point::basepoint().scalar_mul(&a).encode();
        Self { seed, public_key }
    }

    /// Generate a fresh keypair from OS entropy (`/dev/urandom` on Unix, `BCryptGenRandom` on Windows,
    /// or hashed high-res clock fallback).
    pub fn generate() -> Self {
        #[cfg(windows)]
        let seed = {
            let mut seed = [0u8; 32];
            #[link(name = "bcrypt")]
            extern "system" {
                fn BCryptGenRandom(
                    h_algorithm: isize,
                    pb_buffer: *mut u8,
                    cb_buffer: u32,
                    dw_flags: u32,
                ) -> i32;
            }
            const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
            let status = unsafe {
                BCryptGenRandom(0, seed.as_mut_ptr(), 32, BCRYPT_USE_SYSTEM_PREFERRED_RNG)
            };
            if status != 0 {
                fallback_entropy_seed()
            } else {
                seed
            }
        };
        #[cfg(unix)]
        let seed = {
            use std::io::Read;
            let mut seed = [0u8; 32];
            let ok = std::fs::File::open("/dev/urandom")
                .and_then(|mut f| f.read_exact(&mut seed))
                .is_ok();
            if !ok {
                fallback_entropy_seed()
            } else {
                seed
            }
        };
        #[cfg(not(any(windows, unix)))]
        let seed = fallback_entropy_seed();
        Self::from_seed(seed)
    }

    pub fn sign(&self, msg: &[u8]) -> [u8; 64] {
        let h = sha512(&self.seed);
        let mut a = [0u8; 32];
        a.copy_from_slice(&h[0..32]);
        a[0] &= 248;
        a[31] &= 127;
        a[31] |= 64;

        let mut rh = Sha512::new();
        rh.update(&h[32..64]);
        rh.update(msg);
        let r_red = scalar_reduce_64(&rh.finalize());
        let r_enc = Point::basepoint().scalar_mul(&r_red).encode();

        let mut kh = Sha512::new();
        kh.update(&r_enc);
        kh.update(&self.public_key);
        kh.update(msg);
        let k_red = scalar_reduce_64(&kh.finalize());

        let s = scalar_mul_add_mod_l(&k_red, &a, &r_red);
        let mut sig = [0u8; 64];
        sig[0..32].copy_from_slice(&r_enc);
        sig[32..64].copy_from_slice(&s);
        sig
    }

    pub fn public_hex(&self) -> String {
        hex_encode(&self.public_key)
    }

    pub fn seed_hex(&self) -> String {
        hex_encode(&self.seed)
    }

    pub fn save_tkey(&self, path: &std::path::Path, label: &str) -> io::Result<()> {
        let json = format!(
            "{{\n  \"algorithm\": \"ed25519\",\n  \"label\": {},\n  \"public_key\": \"{}\",\n  \"secret_seed\": \"{}\"\n}}\n",
            crate::json::json_escape(label),
            self.public_hex(),
            self.seed_hex(),
        );
        std::fs::write(path, json)
    }

    pub fn load_tkey(path: &std::path::Path) -> io::Result<(Self, String)> {
        let text = std::fs::read_to_string(path)?;
        let val = crate::json::parse_json(&text)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let seed_hex = val
            .get("secret_seed")
            .and_then(|v| v.as_str())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing secret_seed in .tkey"))?;
        let label = val
            .get("label")
            .and_then(|v| v.as_str())
            .unwrap_or("publisher")
            .to_string();
        let seed = hex_decode_32(seed_hex)?;
        Ok((Self::from_seed(seed), label))
    }
}

fn fallback_entropy_seed() -> [u8; 32] {
    let mut h = Sha512::new();
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Ok(d) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            h.update(&d.as_nanos().to_le_bytes());
        }
        h.update(&std::process::id().to_le_bytes());
    }
    let x = 0usize;
    h.update(&(&x as *const usize as usize).to_le_bytes());
    let dig = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&dig[0..32]);
    out
}

/// Verify an RFC 8032 Ed25519 signature (`64` bytes) over `msg` against `public_key` (`32` bytes).
pub fn verify_signature(public_key: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool {
    let Some(a_pt) = Point::decode(public_key) else {
        return false;
    };
    let mut r_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&sig[0..32]);
    let Some(r_pt) = Point::decode(&r_bytes) else {
        return false;
    };
    let mut s_bytes = [0u8; 32];
    s_bytes.copy_from_slice(&sig[32..64]);
    if !scalar_is_canonical(&s_bytes) {
        return false;
    }

    let mut kh = Sha512::new();
    kh.update(&r_bytes);
    kh.update(public_key);
    kh.update(msg);
    let k_red = scalar_reduce_64(&kh.finalize());

    let sb = Point::basepoint().scalar_mul(&s_bytes);
    let r_plus_ka = r_pt.add(a_pt.scalar_mul(&k_red));
    sb.encode() == r_plus_ka.encode()
}

pub fn hex_decode_64(s: &str) -> io::Result<[u8; 64]> {
    if s.len() != 128 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected 128-char hex signature"));
    }
    let lo = hex_decode_32(&s[0..64])?;
    let hi = hex_decode_32(&s[64..128])?;
    let mut out = [0u8; 64];
    out[0..32].copy_from_slice(&lo);
    out[32..64].copy_from_slice(&hi);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha512_matches_nist_fips_180_4_vector() {
        let dig = sha512(b"abc");
        assert_eq!(
            hex_encode(&dig),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
             2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
    }

    #[test]
    fn ed25519_matches_official_rfc_8032_test_vectors() {
        // RFC 8032 Section 7.1 — TEST 1 (empty message)
        let seed1 = hex_decode_32("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60").unwrap();
        let kp1 = Ed25519Keypair::from_seed(seed1);
        assert_eq!(
            kp1.public_hex(),
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
        );
        let sig1 = kp1.sign(b"");
        assert_eq!(
            hex_encode(&sig1),
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        );
        assert!(verify_signature(&kp1.public_key, b"", &sig1));
        assert!(!verify_signature(&kp1.public_key, b"x", &sig1));

        // RFC 8032 Section 7.1 — TEST 2 (1-byte message 0x72)
        let seed2 = hex_decode_32("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb").unwrap();
        let kp2 = Ed25519Keypair::from_seed(seed2);
        assert_eq!(
            kp2.public_hex(),
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"
        );
        let sig2 = kp2.sign(&[0x72]);
        assert_eq!(
            hex_encode(&sig2),
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
             085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
        );
        assert!(verify_signature(&kp2.public_key, &[0x72], &sig2));

        // RFC 8032 Section 7.1 — TEST 3 (2-byte message 0xaf82)
        let seed3 = hex_decode_32("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7").unwrap();
        let kp3 = Ed25519Keypair::from_seed(seed3);
        assert_eq!(
            kp3.public_hex(),
            "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025"
        );
        let sig3 = kp3.sign(&[0xaf, 0x82]);
        assert_eq!(
            hex_encode(&sig3),
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
             18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
        );
        assert!(verify_signature(&kp3.public_key, &[0xaf, 0x82], &sig3));

        // 1-bit signature tamper MUST fail!
        let mut bad_sig = sig3;
        bad_sig[0] ^= 0x01;
        assert!(!verify_signature(&kp3.public_key, &[0xaf, 0x82], &bad_sig));
    }
}
