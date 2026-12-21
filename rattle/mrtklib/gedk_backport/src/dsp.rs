//! Pure-Rust port of `h-shiono/MRTKLIB` core estimation & positioning kernels:
//! - Column-major matrix algebra (`matmul`, `matinv`, `solve`, `lsq`)
//! - Joseph-form Kalman filter measurement update (`filter`)
//! - LAMBDA / MLAMBDA integer least-squares ambiguity resolution (`ld_factor`, `lambda_reduction`, `lambda_search`, `lambda`)
//! - WGS84 geodetic/ECEF/ENU coordinate transforms (`pos2ecef`, `ecef2pos`, `xyz2enu`, `coords_batch`)
//!
//! Contract: Regime B (`0 ULP` bit-exact IEEE-754 binary64 parity vs portable C `mrtk_mat.c`/`mrtk_lambda.c`/`mrtk_coords.c`).
//! Safe pure-Rust Bucket-A backport (100% safe Rust): zero-allocation stack scratch buffers,
//! 4x4 register-blocked `matmul`, 4-column simultaneous LU back-substitution, row-major transposed
//! LAMBDA `ld_factor`/`search`, and fused `sin_cos`-sharing batch WGS84 geodetic transforms.

const PI_MRTK: f64 = 3.1415926535897932;
const RE_WGS84: f64 = 6378137.0;
const FE_WGS84: f64 = 1.0 / 298.257223563;
const LOOPMAX: usize = 10_000;

#[inline]
fn sgn(x: f64) -> f64 {
    if x <= 0.0 { -1.0 } else { 1.0 }
}

#[inline]
fn round_half_up(x: f64) -> f64 {
    (x + 0.5).floor()
}

pub fn dot(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut c = 0.0_f64;
    let mut idx = n;
    while idx > 0 {
        idx -= 1;
        c += a[idx] * b[idx];
    }
    c
}

#[allow(clippy::too_many_arguments)]
fn matmul_nn_fast(
    n: usize,
    k: usize,
    m: usize,
    alpha: f64,
    a: &[f64],
    b: &[f64],
    beta: f64,
    c: &mut [f64],
) {
    let a = &a[..n * m];
    let b = &b[..k * m];
    let c = &mut c[..n * k];

    let mut i = 0usize;
    while i + 4 <= n {
        let mut j = 0usize;
        while j + 4 <= k {
            let mut d0 = [0.0_f64; 4];
            let mut d1 = [0.0_f64; 4];
            let mut d2 = [0.0_f64; 4];
            let mut d3 = [0.0_f64; 4];
            let b0_col = &b[j * m..(j + 1) * m];
            let b1_col = &b[(j + 1) * m..(j + 2) * m];
            let b2_col = &b[(j + 2) * m..(j + 3) * m];
            let b3_col = &b[(j + 3) * m..(j + 4) * m];
            for x in 0..m {
                let a4 = &a[x * n + i..x * n + i + 4];
                let bv0 = b0_col[x];
                let bv1 = b1_col[x];
                let bv2 = b2_col[x];
                let bv3 = b3_col[x];
                for l in 0..4 {
                    d0[l] += a4[l] * bv0;
                    d1[l] += a4[l] * bv1;
                    d2[l] += a4[l] * bv2;
                    d3[l] += a4[l] * bv3;
                }
            }
            let offs = [i + j * n, i + (j + 1) * n, i + (j + 2) * n, i + (j + 3) * n];
            let ds = [d0, d1, d2, d3];
            if beta == 0.0 {
                for col in 0..4 {
                    let dst = &mut c[offs[col]..offs[col] + 4];
                    for l in 0..4 {
                        dst[l] = alpha * ds[col][l];
                    }
                }
            } else {
                for col in 0..4 {
                    let dst = &mut c[offs[col]..offs[col] + 4];
                    for l in 0..4 {
                        dst[l] = alpha * ds[col][l] + beta * dst[l];
                    }
                }
            }
            j += 4;
        }
        while j < k {
            let mut d0 = [0.0_f64; 4];
            let b_col = &b[j * m..(j + 1) * m];
            for x in 0..m {
                let a4 = &a[x * n + i..x * n + i + 4];
                let bv = b_col[x];
                for l in 0..4 {
                    d0[l] += a4[l] * bv;
                }
            }
            let dst = &mut c[i + j * n..i + j * n + 4];
            if beta == 0.0 {
                for l in 0..4 {
                    dst[l] = alpha * d0[l];
                }
            } else {
                for l in 0..4 {
                    dst[l] = alpha * d0[l] + beta * dst[l];
                }
            }
            j += 1;
        }
        i += 4;
    }

    while i < n {
        for j in 0..k {
            let mut d = 0.0_f64;
            let b_col = &b[j * m..(j + 1) * m];
            for x in 0..m {
                d += a[i + x * n] * b_col[x];
            }
            let idx = i + j * n;
            if beta == 0.0 {
                c[idx] = alpha * d;
            } else {
                c[idx] = alpha * d + beta * c[idx];
            }
        }
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn matmul_nt_fast(
    n: usize,
    k: usize,
    m: usize,
    alpha: f64,
    a: &[f64],
    b: &[f64],
    beta: f64,
    c: &mut [f64],
) {
    let a = &a[..n * m];
    let b = &b[..k * m];
    let c = &mut c[..n * k];

    let mut i = 0usize;
    while i + 4 <= n {
        let mut j = 0usize;
        while j + 4 <= k {
            let mut d0 = [0.0_f64; 4];
            let mut d1 = [0.0_f64; 4];
            let mut d2 = [0.0_f64; 4];
            let mut d3 = [0.0_f64; 4];
            for x in 0..m {
                let a4 = &a[x * n + i..x * n + i + 4];
                let b4 = &b[x * k + j..x * k + j + 4];
                let bv0 = b4[0];
                let bv1 = b4[1];
                let bv2 = b4[2];
                let bv3 = b4[3];
                for l in 0..4 {
                    d0[l] += a4[l] * bv0;
                    d1[l] += a4[l] * bv1;
                    d2[l] += a4[l] * bv2;
                    d3[l] += a4[l] * bv3;
                }
            }
            let offs = [i + j * n, i + (j + 1) * n, i + (j + 2) * n, i + (j + 3) * n];
            let ds = [d0, d1, d2, d3];
            if beta == 0.0 {
                for col in 0..4 {
                    let dst = &mut c[offs[col]..offs[col] + 4];
                    for l in 0..4 {
                        dst[l] = alpha * ds[col][l];
                    }
                }
            } else {
                for col in 0..4 {
                    let dst = &mut c[offs[col]..offs[col] + 4];
                    for l in 0..4 {
                        dst[l] = alpha * ds[col][l] + beta * dst[l];
                    }
                }
            }
            j += 4;
        }
        while j < k {
            let mut d0 = [0.0_f64; 4];
            for x in 0..m {
                let a4 = &a[x * n + i..x * n + i + 4];
                let bv = b[j + x * k];
                for l in 0..4 {
                    d0[l] += a4[l] * bv;
                }
            }
            let dst = &mut c[i + j * n..i + j * n + 4];
            if beta == 0.0 {
                for l in 0..4 {
                    dst[l] = alpha * d0[l];
                }
            } else {
                for l in 0..4 {
                    dst[l] = alpha * d0[l] + beta * dst[l];
                }
            }
            j += 1;
        }
        i += 4;
    }

    while i < n {
        for j in 0..k {
            let mut d = 0.0_f64;
            for x in 0..m {
                d += a[i + x * n] * b[j + x * k];
            }
            let idx = i + j * n;
            if beta == 0.0 {
                c[idx] = alpha * d;
            } else {
                c[idx] = alpha * d + beta * c[idx];
            }
        }
        i += 1;
    }
}

/// Column-major matrix multiply `C = alpha * op(A) * op(B) + beta * C`
/// matching `mrtk_mat.c:matmul` (non-LAPACK exact loop order).
#[allow(clippy::too_many_arguments)]
pub fn matmul(
    tr: &str,
    n: usize,
    k: usize,
    m: usize,
    alpha: f64,
    a: &[f64],
    b: &[f64],
    beta: f64,
    c: &mut [f64],
) {
    let bytes = tr.as_bytes();
    let f = if bytes[0] == b'N' {
        if bytes[1] == b'N' { 1 } else { 2 }
    } else if bytes[1] == b'N' {
        3
    } else {
        4
    };
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust
            && n >= 1
            && n <= 64
            && k >= 1
            && k <= 64
            && m >= 1
            && m <= 64
        {
            crate::rattle_bridge::matmul_rattle(mode, f, n, k, m, alpha, a, b, beta, c);
            return;
        }
    }
    matmul_rust(f, n, k, m, alpha, a, b, beta, c);
}

#[allow(clippy::too_many_arguments)]
fn matmul_rust(
    f: u32,
    n: usize,
    k: usize,
    m: usize,
    alpha: f64,
    a: &[f64],
    b: &[f64],
    beta: f64,
    c: &mut [f64],
) {
    match f {
        1 => matmul_nn_fast(n, k, m, alpha, a, b, beta, c),
        2 => matmul_nt_fast(n, k, m, alpha, a, b, beta, c),
        _ if k < 4 => {
            for i in 0..n {
                let a_col = &a[i * m..(i + 1) * m];
                for j in 0..k {
                    let mut d = 0.0_f64;
                    if f == 3 {
                        let b_col = &b[j * m..(j + 1) * m];
                        for x in 0..m {
                            d += a_col[x] * b_col[x];
                        }
                    } else {
                        for x in 0..m {
                            d += a_col[x] * b[j + x * k];
                        }
                    }
                    let idx = i + j * n;
                    if beta == 0.0 {
                        c[idx] = alpha * d;
                    } else {
                        c[idx] = alpha * d + beta * c[idx];
                    }
                }
            }
        }
        _ if n * m <= 1024 => {
            let mut at = [0.0_f64; 1024];
            for i in 0..n {
                for x in 0..m {
                    at[i + x * n] = a[x + i * m];
                }
            }
            if f == 3 {
                matmul_nn_fast(n, k, m, alpha, &at, b, beta, c);
            } else {
                matmul_nt_fast(n, k, m, alpha, &at, b, beta, c);
            }
        }
        _ => {
            let mut at = vec![0.0_f64; n * m];
            for i in 0..n {
                for x in 0..m {
                    at[i + x * n] = a[x + i * m];
                }
            }
            if f == 3 {
                matmul_nn_fast(n, k, m, alpha, &at, b, beta, c);
            } else {
                matmul_nt_fast(n, k, m, alpha, &at, b, beta, c);
            }
        }
    }
}

fn ludcmp_in(a: &mut [f64], n: usize, indx: &mut [usize], vv: &mut [f64]) -> Result<f64, i32> {
    let a = &mut a[..n * n];
    let indx = &mut indx[..n];
    let vv = &mut vv[..n];
    let mut d = 1.0_f64;
    for i in 0..n {
        let mut big = 0.0_f64;
        for j in 0..n {
            let tmp = a[i + j * n].abs();
            if tmp > big {
                big = tmp;
            }
        }
        if big > 0.0 {
            vv[i] = 1.0 / big;
        } else {
            return Err(-1);
        }
    }
    for j in 0..n {
        let jn = j * n;
        for i in 0..j {
            let mut s = a[i + jn];
            for k in 0..i {
                s -= a[i + k * n] * a[k + jn];
            }
            a[i + jn] = s;
        }
        let mut big = 0.0_f64;
        let mut imax = j;
        let mut i = j;
        while i + 4 <= n {
            let mut s = [a[i + jn], a[i + 1 + jn], a[i + 2 + jn], a[i + 3 + jn]];
            for k in 0..j {
                let akj = a[k + jn];
                let a4 = &a[k * n + i..k * n + i + 4];
                for l in 0..4 {
                    s[l] -= a4[l] * akj;
                }
            }
            a[jn + i..jn + i + 4].copy_from_slice(&s);
            for l in 0..4 {
                let tmp = vv[i + l] * s[l].abs();
                if tmp >= big {
                    big = tmp;
                    imax = i + l;
                }
            }
            i += 4;
        }
        while i < n {
            let mut s = a[i + jn];
            for k in 0..j {
                s -= a[i + k * n] * a[k + jn];
            }
            a[i + jn] = s;
            let tmp = vv[i] * s.abs();
            if tmp >= big {
                big = tmp;
                imax = i;
            }
            i += 1;
        }
        if j != imax {
            for k in 0..n {
                a.swap(imax + k * n, j + k * n);
            }
            d = -d;
            vv[imax] = vv[j];
        }
        indx[j] = imax;
        if a[j + jn] == 0.0 {
            return Err(-1);
        }
        if j + 1 < n {
            let tmp = 1.0 / a[j + jn];
            for v in &mut a[jn + j + 1..jn + n] {
                *v *= tmp;
            }
        }
    }
    Ok(d)
}

fn lubksb_x4(a: &[f64], n: usize, indx: &[usize], rhs: &mut [f64]) {
    let a = &a[..n * n];
    let indx = &indx[..n];
    let rhs = &mut rhs[..4 * n];
    let mut has_ii = false;
    let mut ii = 0usize;
    for i in 0..n {
        let ip = indx[i];
        let mut s = [rhs[4 * ip], rhs[4 * ip + 1], rhs[4 * ip + 2], rhs[4 * ip + 3]];
        let cur = [rhs[4 * i], rhs[4 * i + 1], rhs[4 * i + 2], rhs[4 * i + 3]];
        rhs[4 * ip..4 * ip + 4].copy_from_slice(&cur);
        if has_ii {
            for j in ii..i {
                let aij = a[i + j * n];
                let bj = &rhs[4 * j..4 * j + 4];
                for l in 0..4 {
                    s[l] -= aij * bj[l];
                }
            }
        } else if s[0] != 0.0 || s[1] != 0.0 || s[2] != 0.0 || s[3] != 0.0 {
            has_ii = true;
            ii = i;
        }
        rhs[4 * i..4 * i + 4].copy_from_slice(&s);
    }
    for i in (0..n).rev() {
        let mut s = [rhs[4 * i], rhs[4 * i + 1], rhs[4 * i + 2], rhs[4 * i + 3]];
        for j in (i + 1)..n {
            let aij = a[i + j * n];
            let bj = &rhs[4 * j..4 * j + 4];
            for l in 0..4 {
                s[l] -= aij * bj[l];
            }
        }
        let diag = a[i + i * n];
        let dst = &mut rhs[4 * i..4 * i + 4];
        for l in 0..4 {
            dst[l] = s[l] / diag;
        }
    }
}

fn lubksb(a: &[f64], n: usize, indx: &[usize], b: &mut [f64]) {
    let mut ii: isize = -1;
    for i in 0..n {
        let ip = indx[i];
        let mut s = b[ip];
        b[ip] = b[i];
        if ii >= 0 {
            for j in (ii as usize)..i {
                s -= a[i + j * n] * b[j];
            }
        } else if s != 0.0 {
            ii = i as isize;
        }
        b[i] = s;
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i + j * n] * b[j];
        }
        b[i] = s / a[i + i * n];
    }
}

fn matinv_rust(a: &mut [f64], n: usize) -> i32 {
    if n == 0 {
        return 0;
    }
    if n <= 32 {
        let nn = n * n;
        let mut b = [0.0_f64; 1024];
        let mut indx = [0usize; 32];
        let mut vv = [0.0_f64; 32];
        b[..nn].copy_from_slice(&a[..nn]);
        if ludcmp_in(&mut b, n, &mut indx, &mut vv).is_err() {
            return -1;
        }
        let mut rhs = [0.0_f64; 128];
        let mut j = 0usize;
        while j + 4 <= n {
            rhs[..4 * n].fill(0.0);
            rhs[4 * j] = 1.0;
            rhs[4 * (j + 1) + 1] = 1.0;
            rhs[4 * (j + 2) + 2] = 1.0;
            rhs[4 * (j + 3) + 3] = 1.0;
            lubksb_x4(&b, n, &indx, &mut rhs);
            let c0 = j * n;
            let c1 = (j + 1) * n;
            let c2 = (j + 2) * n;
            let c3 = (j + 3) * n;
            for r in 0..n {
                a[c0 + r] = rhs[4 * r];
                a[c1 + r] = rhs[4 * r + 1];
                a[c2 + r] = rhs[4 * r + 2];
                a[c3 + r] = rhs[4 * r + 3];
            }
            j += 4;
        }
        while j < n {
            let col = &mut a[j * n..(j + 1) * n];
            col.fill(0.0);
            col[j] = 1.0;
            lubksb(&b, n, &indx, col);
            j += 1;
        }
        return 0;
    }

    let mut indx = vec![0usize; n];
    let mut vv = vec![0.0_f64; n];
    let mut b = a[..n * n].to_vec();
    if ludcmp_in(&mut b, n, &mut indx, &mut vv).is_err() {
        return -1;
    }
    for j in 0..n {
        let col = &mut a[j * n..(j + 1) * n];
        col.fill(0.0);
        col[j] = 1.0;
        lubksb(&b, n, &indx, col);
    }
    0
}

pub fn matinv(a: &mut [f64], n: usize) -> i32 {
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust && n >= 1 && n <= 32 {
            return crate::rattle_bridge::matinv_rattle(mode, a, n);
        }
    }
    matinv_rust(a, n)
}

pub fn solve(tr: &str, a: &[f64], y: &[f64], n: usize, m: usize, x: &mut [f64]) -> i32 {
    let f = if tr.as_bytes()[0] == b'N' { 1 } else { 3 };
    if n <= 32 {
        let mut b = [0.0_f64; 1024];
        b[..n * n].copy_from_slice(&a[..n * n]);
        let info = matinv_rust(&mut b, n);
        if info == 0 {
            matmul_rust(f, n, m, n, 1.0, &b, y, 0.0, x);
        }
        return info;
    }
    let mut b = a[..n * n].to_vec();
    let info = matinv_rust(&mut b, n);
    if info == 0 {
        matmul_rust(f, n, m, n, 1.0, &b, y, 0.0, x);
    }
    info
}

pub fn lsq(a: &[f64], y: &[f64], n: usize, m: usize, x: &mut [f64], q: &mut [f64]) -> i32 {
    if m < n {
        return -1;
    }
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust && n >= 1 && n <= 32 && m <= 64 {
            return crate::rattle_bridge::lsq_rattle(mode, a, y, n, m, x, q);
        }
    }
    if n <= 32 {
        let mut ay = [0.0_f64; 32];
        matmul_nn_fast(n, 1, m, 1.0, a, y, 0.0, &mut ay);
        matmul_nt_fast(n, n, m, 1.0, a, a, 0.0, q);
        let info = matinv_rust(q, n);
        if info == 0 {
            matmul_nn_fast(n, 1, n, 1.0, q, &ay, 0.0, x);
        }
        return info;
    }
    let mut ay = vec![0.0_f64; n];
    matmul_nn_fast(n, 1, m, 1.0, a, y, 0.0, &mut ay);
    matmul_nt_fast(n, n, m, 1.0, a, a, 0.0, q);
    let info = matinv_rust(q, n);
    if info == 0 {
        matmul_nn_fast(n, 1, n, 1.0, q, &ay, 0.0, x);
    }
    info
}

#[allow(clippy::too_many_arguments)]
fn filter_inner(
    x: &[f64],
    p: &[f64],
    h: &[f64],
    v: &[f64],
    r: &[f64],
    n: usize,
    m: usize,
    xp: &mut [f64],
    pp: &mut [f64],
) -> i32 {
    if n <= 32 && m <= 32 {
        let mut f = [0.0_f64; 1024];
        let mut q = [0.0_f64; 1024];
        let mut k = [0.0_f64; 1024];
        let mut a = [0.0_f64; 1024];
        let mut ap = [0.0_f64; 1024];

        q[..m * m].copy_from_slice(&r[..m * m]);
        for i in 0..n {
            a[i + i * n] = 1.0;
        }
        xp[..n].copy_from_slice(&x[..n]);

        matmul_nn_fast(n, m, n, 1.0, p, h, 0.0, &mut f);
        matmul_rust(3, m, m, n, 1.0, h, &f, 1.0, &mut q);
        let info = matinv_rust(&mut q, m);
        if info == 0 {
            matmul_nn_fast(n, m, m, 1.0, &f, &q, 0.0, &mut k);
            matmul_nn_fast(n, 1, m, 1.0, &k, v, 1.0, xp);
            matmul_nt_fast(n, n, m, -1.0, &k, h, 1.0, &mut a);
            matmul_nn_fast(n, n, n, 1.0, &a, p, 0.0, &mut ap);
            matmul_nt_fast(n, n, n, 1.0, &ap, &a, 0.0, pp);
            matmul_nn_fast(n, m, m, 1.0, &k, r, 0.0, &mut f);
            matmul_nt_fast(n, n, m, 1.0, &f, &k, 1.0, pp);
        }
        return info;
    }

    let mut f = vec![0.0_f64; n * m];
    let mut q = r[..m * m].to_vec();
    let mut k = vec![0.0_f64; n * m];
    let mut a = vec![0.0_f64; n * n];
    for i in 0..n {
        a[i + i * n] = 1.0;
    }
    let mut ap = vec![0.0_f64; n * n];

    xp[..n].copy_from_slice(&x[..n]);
    matmul_nn_fast(n, m, n, 1.0, p, h, 0.0, &mut f);
    matmul_rust(3, m, m, n, 1.0, h, &f, 1.0, &mut q);
    let info = matinv_rust(&mut q, m);
    if info == 0 {
        matmul_nn_fast(n, m, m, 1.0, &f, &q, 0.0, &mut k);
        matmul_nn_fast(n, 1, m, 1.0, &k, v, 1.0, xp);
        matmul_nt_fast(n, n, m, -1.0, &k, h, 1.0, &mut a);
        matmul_nn_fast(n, n, n, 1.0, &a, p, 0.0, &mut ap);
        matmul_nt_fast(n, n, n, 1.0, &ap, &a, 0.0, pp);
        matmul_nn_fast(n, m, m, 1.0, &k, r, 0.0, &mut f);
        matmul_nt_fast(n, n, m, 1.0, &f, &k, 1.0, pp);
    }
    info
}

/// Joseph-form Kalman filter measurement update matching `mrtk_mat.c:filter`.
pub fn filter(
    x: &mut [f64],
    p: &mut [f64],
    h: &[f64],
    v: &[f64],
    r: &[f64],
    n: usize,
    m: usize,
) -> i32 {
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust && n >= 1 && n <= 32 && m >= 1 && m <= 32 {
            return crate::rattle_bridge::filter_rattle(mode, x, p, h, v, r, n, m);
        }
    }
    if n <= 32 && m <= 32 {
        let mut ix = [0usize; 32];
        let mut k = 0usize;
        for i in 0..n {
            if x[i] != 0.0 && p[i + i * n] > 0.0 {
                ix[k] = i;
                k += 1;
            }
        }
        if k == 0 {
            return 0;
        }
        let mut x_ = [0.0_f64; 32];
        let mut xp_ = [0.0_f64; 32];
        let mut p_ = [0.0_f64; 1024];
        let mut pp_ = [0.0_f64; 1024];
        let mut h_ = [0.0_f64; 1024];
        for i in 0..k {
            let ixi = ix[i];
            x_[i] = x[ixi];
            for j in 0..k {
                p_[i + j * k] = p[ixi + ix[j] * n];
            }
            for j in 0..m {
                h_[i + j * k] = h[ixi + j * n];
            }
        }
        let info = filter_inner(&x_, &p_, &h_, v, r, k, m, &mut xp_, &mut pp_);
        if info == 0 {
            for i in 0..k {
                let ixi = ix[i];
                x[ixi] = xp_[i];
                for j in 0..k {
                    p[ixi + ix[j] * n] = pp_[i + j * k];
                }
            }
        }
        return info;
    }

    let mut ix = Vec::with_capacity(n);
    for i in 0..n {
        if x[i] != 0.0 && p[i + i * n] > 0.0 {
            ix.push(i);
        }
    }
    let k = ix.len();
    let mut x_ = vec![0.0_f64; k];
    let mut xp_ = vec![0.0_f64; k];
    let mut p_ = vec![0.0_f64; k * k];
    let mut pp_ = vec![0.0_f64; k * k];
    let mut h_ = vec![0.0_f64; k * m];
    for i in 0..k {
        x_[i] = x[ix[i]];
        for j in 0..k {
            p_[i + j * k] = p[ix[i] + ix[j] * n];
        }
        for j in 0..m {
            h_[i + j * k] = h[ix[i] + j * n];
        }
    }
    let info = filter_inner(&x_, &p_, &h_, v, r, k, m, &mut xp_, &mut pp_);
    if info == 0 {
        for i in 0..k {
            x[ix[i]] = xp_[i];
            for j in 0..k {
                p[ix[i] + ix[j] * n] = pp_[i + j * k];
            }
        }
    }
    info
}

// ============================================================================
// LAMBDA / MLAMBDA Integer Least Squares (`mrtk_lambda.c`)
// ============================================================================

/// LD factorization `Q = L' * diag(D) * L` with row-major transposed working matrix.
pub fn ld_factor(n: usize, q: &[f64], l: &mut [f64], d: &mut [f64]) -> i32 {
    if n <= 32 {
        let mut a_t = [0.0_f64; 1024];
        for r in 0..n {
            let rn = r * n;
            for c in 0..=r {
                a_t[rn + c] = q[r + c * n];
            }
        }
        let mut row_l = [0.0_f64; 32];
        for i in (0..n).rev() {
            let in_off = i * n;
            let di = a_t[in_off + i];
            d[i] = di;
            if di <= 0.0 {
                return -1;
            }
            let sq = di.sqrt();
            let a_row = &a_t[in_off..in_off + i + 1];
            for j in 0..=i {
                row_l[j] = a_row[j] / sq;
            }
            for j in 0..i {
                let lj = row_l[j];
                let dst = &mut a_t[j * n..j * n + j + 1];
                let src = &row_l[..j + 1];
                for k in 0..=j {
                    dst[k] -= src[k] * lj;
                }
            }
            let diag = row_l[i];
            for j in 0..=i {
                l[i + j * n] = row_l[j] / diag;
            }
        }
        return 0;
    }

    let mut a = q[..n * n].to_vec();
    for i in (0..n).rev() {
        d[i] = a[i + i * n];
        if d[i] <= 0.0 {
            return -1;
        }
        let sq = d[i].sqrt();
        for j in 0..=i {
            l[i + j * n] = a[i + j * n] / sq;
        }
        for j in 0..i {
            for k in 0..=j {
                a[j + k * n] -= l[i + k * n] * l[i + j * n];
            }
        }
        let diag = l[i + i * n];
        for j in 0..=i {
            l[i + j * n] /= diag;
        }
    }
    0
}

#[inline]
fn gauss(n: usize, l: &mut [f64], z: &mut [f64], i: usize, j: usize) {
    let muf = round_half_up(l[i + j * n]);
    if muf != 0.0 && muf == muf {
        let jn = j * n;
        let in_off = i * n;
        // Split non-overlapping columns j < i so LLVM auto-vectorizes unit-stride AXPY cleanly
        let (l_left, l_right) = l.split_at_mut(in_off);
        let l_j = &mut l_left[jn + i..jn + n];
        let l_i = &l_right[i..n];
        for k in 0..(n - i) {
            l_j[k] -= muf * l_i[k];
        }
        let (z_left, z_right) = z.split_at_mut(in_off);
        let z_j = &mut z_left[jn..jn + n];
        let z_i = &z_right[..n];
        for k in 0..n {
            z_j[k] -= muf * z_i[k];
        }
    }
}

#[inline]
fn perm(n: usize, l: &mut [f64], d: &mut [f64], j: usize, del: f64, z: &mut [f64]) {
    let jn = j * n;
    let j1n = (j + 1) * n;
    let eta = d[j] / del;
    let lji = l[j + 1 + jn];
    let lam = d[j + 1] * lji / del;
    d[j] = eta * d[j + 1];
    d[j + 1] = del;
    for k in 0..j {
        let kn = k * n;
        let a0 = l[j + kn];
        let a1 = l[j + 1 + kn];
        l[j + kn] = -lji * a0 + a1;
        l[j + 1 + kn] = eta * a0 + lam * a1;
    }
    l[j + 1 + jn] = lam;
    let (l_left, l_right) = l.split_at_mut(j1n);
    l_left[jn + j + 2..jn + n].swap_with_slice(&mut l_right[j + 2..n]);
    let (z_left, z_right) = z.split_at_mut(j1n);
    z_left[jn..jn + n].swap_with_slice(&mut z_right[..n]);
}

fn reduction(n: usize, l: &mut [f64], d: &mut [f64], z: &mut [f64]) {
    if n < 2 {
        return;
    }
    let mut j: isize = (n - 2) as isize;
    let mut k: isize = (n - 2) as isize;
    while j >= 0 {
        let ju = j as usize;
        if j <= k {
            for i in (ju + 1)..n {
                gauss(n, l, z, i, ju);
            }
        }
        let lj = l[ju + 1 + ju * n];
        let del = d[ju] + lj * lj * d[ju + 1];
        if del + 1e-6 < d[ju + 1] {
            perm(n, l, d, ju, del, z);
            k = j;
            j = (n - 2) as isize;
        } else {
            j -= 1;
        }
    }
}

fn search(
    n: usize,
    m: usize,
    l: &[f64],
    d: &[f64],
    zs: &[f64],
    zn: &mut [f64],
    s: &mut [f64],
) -> i32 {
    if n <= 32 {
        // Transpose L once to row-major `lt` so every tree descent is unit-stride auto-vectorizable
        let mut lt = [0.0_f64; 1024];
        for r in 0..n {
            let rn = r * n;
            for c in 0..=r {
                lt[rn + c] = l[r + c * n];
            }
        }
        let mut st = [0.0_f64; 1024];
        let mut dist = [0.0_f64; 32];
        let mut zb = [0.0_f64; 32];
        let mut z = [0.0_f64; 32];
        let mut step = [0.0_f64; 32];

        let mut nn = 0usize;
        let mut imax = 0usize;
        let mut maxdist = 1e99_f64;

        let mut k = n - 1;
        dist[k] = 0.0;
        zb[k] = zs[k];
        z[k] = round_half_up(zb[k]);
        let mut y = zb[k] - z[k];
        step[k] = sgn(y);

        let mut c = 0usize;
        while c < LOOPMAX {
            let newdist = dist[k] + y * y / d[k];
            if newdist < maxdist {
                if k != 0 {
                    k -= 1;
                    dist[k] = newdist;
                    let dz = z[k + 1] - zb[k + 1];
                    let cur_row = k * n;
                    let prev_row = (k + 1) * n;
                    let (st_lo, st_hi) = st.split_at_mut(prev_row);
                    let dst = &mut st_lo[cur_row..cur_row + k + 1];
                    let sp = &st_hi[..k + 1];
                    let lp = &lt[prev_row..prev_row + k + 1];
                    for i in 0..=k {
                        dst[i] = sp[i] + dz * lp[i];
                    }
                    zb[k] = zs[k] + st[cur_row + k];
                    z[k] = round_half_up(zb[k]);
                    y = zb[k] - z[k];
                    step[k] = sgn(y);
                } else {
                    if nn < m {
                        if nn == 0 || newdist > s[imax] {
                            imax = nn;
                        }
                        zn[nn * n..(nn + 1) * n].copy_from_slice(&z[..n]);
                        s[nn] = newdist;
                        nn += 1;
                    } else {
                        if newdist < s[imax] {
                            zn[imax * n..(imax + 1) * n].copy_from_slice(&z[..n]);
                            s[imax] = newdist;
                            imax = 0;
                            for i in 0..m {
                                if s[imax] < s[i] {
                                    imax = i;
                                }
                            }
                        }
                        maxdist = s[imax];
                    }
                    z[0] += step[0];
                    y = zb[0] - z[0];
                    step[0] = -step[0] - sgn(step[0]);
                }
            } else if k == n - 1 {
                break;
            } else {
                k += 1;
                z[k] += step[k];
                y = zb[k] - z[k];
                step[k] = -step[k] - sgn(step[k]);
            }
            c += 1;
        }

        for i in 0..m.saturating_sub(1) {
            for j in (i + 1)..m {
                if s[i] < s[j] {
                    continue;
                }
                s.swap(i, j);
                for kk in 0..n {
                    zn.swap(kk + i * n, kk + j * n);
                }
            }
        }
        return if c >= LOOPMAX { -1 } else { 0 };
    }

    let mut s_mat = vec![0.0_f64; n * n];
    let mut dist = vec![0.0_f64; n];
    let mut zb = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];
    let mut step = vec![0.0_f64; n];

    let mut nn = 0usize;
    let mut imax = 0usize;
    let mut maxdist = 1e99_f64;

    let mut k = n - 1;
    dist[k] = 0.0;
    zb[k] = zs[k];
    z[k] = round_half_up(zb[k]);
    let mut y = zb[k] - z[k];
    step[k] = sgn(y);

    let mut c = 0usize;
    while c < LOOPMAX {
        let newdist = dist[k] + y * y / d[k];
        if newdist < maxdist {
            if k != 0 {
                k -= 1;
                dist[k] = newdist;
                for i in 0..=k {
                    s_mat[k + i * n] =
                        s_mat[k + 1 + i * n] + (z[k + 1] - zb[k + 1]) * l[k + 1 + i * n];
                }
                zb[k] = zs[k] + s_mat[k + k * n];
                z[k] = round_half_up(zb[k]);
                y = zb[k] - z[k];
                step[k] = sgn(y);
            } else {
                if nn < m {
                    if nn == 0 || newdist > s[imax] {
                        imax = nn;
                    }
                    zn[nn * n..(nn + 1) * n].copy_from_slice(&z[..n]);
                    s[nn] = newdist;
                    nn += 1;
                } else {
                    if newdist < s[imax] {
                        zn[imax * n..(imax + 1) * n].copy_from_slice(&z[..n]);
                        s[imax] = newdist;
                        imax = 0;
                        for i in 0..m {
                            if s[imax] < s[i] {
                                imax = i;
                            }
                        }
                    }
                    maxdist = s[imax];
                }
                z[0] += step[0];
                y = zb[0] - z[0];
                step[0] = -step[0] - sgn(step[0]);
            }
        } else if k == n - 1 {
            break;
        } else {
            k += 1;
            z[k] += step[k];
            y = zb[k] - z[k];
            step[k] = -step[k] - sgn(step[k]);
        }
        c += 1;
    }

    for i in 0..m.saturating_sub(1) {
        for j in (i + 1)..m {
            if s[i] < s[j] {
                continue;
            }
            s.swap(i, j);
            for kk in 0..n {
                zn.swap(kk + i * n, kk + j * n);
            }
        }
    }
    if c >= LOOPMAX { -1 } else { 0 }
}

pub fn lambda_reduction(n: usize, q: &[f64], z: &mut [f64]) -> i32 {
    if n == 0 {
        return -1;
    }
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust && n <= 32 {
            return crate::rattle_bridge::lambda_reduction_rattle(mode, n, q, z);
        }
    }
    z[..n * n].fill(0.0);
    for i in 0..n {
        z[i + i * n] = 1.0;
    }
    if n <= 32 {
        let mut l = [0.0_f64; 1024];
        let mut d = [0.0_f64; 32];
        let info = ld_factor(n, q, &mut l, &mut d);
        if info != 0 {
            return info;
        }
        reduction(n, &mut l, &mut d, z);
        return 0;
    }
    let mut l = vec![0.0_f64; n * n];
    let mut d = vec![0.0_f64; n];
    let info = ld_factor(n, q, &mut l, &mut d);
    if info != 0 {
        return info;
    }
    reduction(n, &mut l, &mut d, z);
    0
}

pub fn lambda(n: usize, m: usize, a: &[f64], q: &[f64], f: &mut [f64], s: &mut [f64]) -> i32 {
    if n == 0 || m == 0 {
        return -1;
    }
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust && n <= 32 && m <= 8 {
            return crate::rattle_bridge::lambda_rattle(mode, n, m, a, q, f, s);
        }
    }
    if n <= 32 && m <= 8 {
        let mut l = [0.0_f64; 1024];
        let mut d = [0.0_f64; 32];
        let mut z_mat = [0.0_f64; 1024];
        for i in 0..n {
            z_mat[i + i * n] = 1.0;
        }
        let mut z_vec = [0.0_f64; 32];
        let mut e = [0.0_f64; 256];

        let mut info = ld_factor(n, q, &mut l, &mut d);
        if info == 0 {
            reduction(n, &mut l, &mut d, &mut z_mat);
            matmul_rust(3, n, 1, n, 1.0, &z_mat, a, 0.0, &mut z_vec);
            info = search(n, m, &l, &d, &z_vec, &mut e, s);
            if info == 0 {
                info = solve("T", &z_mat, &e, n, m, f);
            }
        }
        return info;
    }

    let mut l = vec![0.0_f64; n * n];
    let mut d = vec![0.0_f64; n];
    let mut z_mat = vec![0.0_f64; n * n];
    for i in 0..n {
        z_mat[i + i * n] = 1.0;
    }
    let mut z_vec = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n * m];

    let mut info = ld_factor(n, q, &mut l, &mut d);
    if info == 0 {
        reduction(n, &mut l, &mut d, &mut z_mat);
        matmul_rust(3, n, 1, n, 1.0, &z_mat, a, 0.0, &mut z_vec);
        info = search(n, m, &l, &d, &z_vec, &mut e, s);
        if info == 0 {
            info = solve("T", &z_mat, &e, n, m, f);
        }
    }
    info
}

// ============================================================================
// WGS84 Geodetic / ECEF / ENU Coordinate Transforms (`mrtk_coords.c`)
// ============================================================================

pub fn pos2ecef(pos: &[f64; 3], r: &mut [f64; 3]) {
    let (sinp, cosp) = pos[0].sin_cos();
    let (sinl, cosl) = pos[1].sin_cos();
    let e2 = FE_WGS84 * (2.0 - FE_WGS84);
    let v = RE_WGS84 / (1.0 - e2 * sinp * sinp).sqrt();
    r[0] = (v + pos[2]) * cosp * cosl;
    r[1] = (v + pos[2]) * cosp * sinl;
    r[2] = (v * (1.0 - e2) + pos[2]) * sinp;
}

pub fn ecef2pos(r: &[f64; 3], pos: &mut [f64; 3]) {
    let e2 = FE_WGS84 * (2.0 - FE_WGS84);
    let r2 = dot(r, r, 2);
    let mut z = r[2];
    let mut zk = 0.0_f64;
    let mut v = RE_WGS84;
    while (z - zk).abs() >= 1e-4 {
        zk = z;
        let sinp = z / (r2 + z * z).sqrt();
        v = RE_WGS84 / (1.0 - e2 * sinp * sinp).sqrt();
        z = r[2] + v * e2 * sinp;
    }
    pos[0] = if r2 > 1e-12 {
        (z / r2.sqrt()).atan()
    } else if r[2] > 0.0 {
        PI_MRTK / 2.0
    } else {
        -PI_MRTK / 2.0
    };
    pos[1] = if r2 > 1e-12 {
        r[1].atan2(r[0])
    } else {
        0.0
    };
    pos[2] = (r2 + z * z).sqrt() - v;
}

pub fn xyz2enu(pos: &[f64; 3], e: &mut [f64; 9]) {
    let (sinp, cosp) = pos[0].sin_cos();
    let (sinl, cosl) = pos[1].sin_cos();
    e[0] = -sinl;
    e[3] = cosl;
    e[6] = 0.0;
    e[1] = -sinp * cosl;
    e[4] = -sinp * sinl;
    e[7] = cosp;
    e[2] = cosp * cosl;
    e[5] = cosp * sinl;
    e[8] = sinp;
}

/// Fused batch geodetic round-trip + ENU transform sharing `sin_cos()` across
/// `pos2ecef` and `xyz2enu` via SoA staging and 4-wide block WGS84 algebra (`0 ULP` exact).
pub fn coords_batch(
    pos_in: &[f64],
    ecef_out: &mut [f64],
    pos_rt: &mut [f64],
    enu_out: &mut [f64],
    n: usize,
) {
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust && n >= 1 && n <= 4096 {
            crate::rattle_bridge::coords_batch_rattle(mode, pos_in, ecef_out, pos_rt, enu_out, n);
            return;
        }
    }
    const CHUNK: usize = 256;
    let e2 = FE_WGS84 * (2.0 - FE_WGS84);
    let one_m_e2 = 1.0 - e2;

    let mut h_in = [0.0_f64; CHUNK];
    let mut sinp = [0.0_f64; CHUNK];
    let mut cosp = [0.0_f64; CHUNK];
    let mut sinl = [0.0_f64; CHUNK];
    let mut cosl = [0.0_f64; CHUNK];
    let mut z_over_r = [0.0_f64; CHUNK];
    let mut r2_arr = [0.0_f64; CHUNK];
    let mut h_out = [0.0_f64; CHUNK];

    let mut off = 0usize;
    while off < n {
        let cnt = (n - off).min(CHUNK);
        for i in 0..cnt {
            let p = 3 * (off + i);
            let (sp, cp) = pos_in[p].sin_cos();
            let (sl, cl) = pos_in[p + 1].sin_cos();
            sinp[i] = sp;
            cosp[i] = cp;
            sinl[i] = sl;
            cosl[i] = cl;
            h_in[i] = pos_in[p + 2];
        }

        let ec_slice = &mut ecef_out[3 * off..3 * (off + cnt)];
        let en_slice = &mut enu_out[9 * off..9 * (off + cnt)];

        let mut i = 0usize;
        while i + 4 <= cnt {
            let sp = [sinp[i], sinp[i + 1], sinp[i + 2], sinp[i + 3]];
            let cp = [cosp[i], cosp[i + 1], cosp[i + 2], cosp[i + 3]];
            let sl = [sinl[i], sinl[i + 1], sinl[i + 2], sinl[i + 3]];
            let cl = [cosl[i], cosl[i + 1], cosl[i + 2], cosl[i + 3]];
            let hv = [h_in[i], h_in[i + 1], h_in[i + 2], h_in[i + 3]];

            let mut rx = [0.0_f64; 4];
            let mut ry = [0.0_f64; 4];
            let mut rz = [0.0_f64; 4];
            let mut r2 = [0.0_f64; 4];
            for l in 0..4 {
                let v = RE_WGS84 / (1.0 - (e2 * sp[l]) * sp[l]).sqrt();
                let vh_cp = (v + hv[l]) * cp[l];
                rx[l] = vh_cp * cl[l];
                ry[l] = vh_cp * sl[l];
                rz[l] = (v * one_m_e2 + hv[l]) * sp[l];
                r2[l] = ry[l] * ry[l] + rx[l] * rx[l];
            }

            for l in 0..4 {
                let p = 3 * (i + l);
                ec_slice[p] = rx[l];
                ec_slice[p + 1] = ry[l];
                ec_slice[p + 2] = rz[l];

                let eo = 9 * (i + l);
                en_slice[eo] = -sl[l];
                en_slice[eo + 1] = -sp[l] * cl[l];
                en_slice[eo + 2] = cp[l] * cl[l];
                en_slice[eo + 3] = cl[l];
                en_slice[eo + 4] = -sp[l] * sl[l];
                en_slice[eo + 5] = cp[l] * sl[l];
                en_slice[eo + 6] = 0.0;
                en_slice[eo + 7] = cp[l];
                en_slice[eo + 8] = sp[l];
            }

            let mut zv = rz;
            let mut zkv = [0.0_f64; 4];
            let mut vv = [RE_WGS84; 4];
            loop {
                let active = [
                    (zv[0] - zkv[0]).abs() >= 1e-4,
                    (zv[1] - zkv[1]).abs() >= 1e-4,
                    (zv[2] - zkv[2]).abs() >= 1e-4,
                    (zv[3] - zkv[3]).abs() >= 1e-4,
                ];
                if !(active[0] || active[1] || active[2] || active[3]) {
                    break;
                }
                let mut v_new = [0.0_f64; 4];
                let mut z_new = [0.0_f64; 4];
                for l in 0..4 {
                    let s = zv[l] / (r2[l] + zv[l] * zv[l]).sqrt();
                    let vn = RE_WGS84 / (1.0 - (e2 * s) * s).sqrt();
                    v_new[l] = vn;
                    z_new[l] = rz[l] + (vn * e2) * s;
                }
                for l in 0..4 {
                    if active[l] {
                        zkv[l] = zv[l];
                        vv[l] = v_new[l];
                        zv[l] = z_new[l];
                    }
                }
            }

            for l in 0..4 {
                r2_arr[i + l] = r2[l];
                z_over_r[i + l] = zv[l] / r2[l].sqrt();
                h_out[i + l] = (r2[l] + zv[l] * zv[l]).sqrt() - vv[l];
            }
            i += 4;
        }

        while i < cnt {
            let sp = sinp[i];
            let cp = cosp[i];
            let sl = sinl[i];
            let cl = cosl[i];
            let h = h_in[i];

            let v = RE_WGS84 / (1.0 - e2 * sp * sp).sqrt();
            let vh_cp = (v + h) * cp;
            let rx = vh_cp * cl;
            let ry = vh_cp * sl;
            let rz = (v * one_m_e2 + h) * sp;
            ec_slice[3 * i] = rx;
            ec_slice[3 * i + 1] = ry;
            ec_slice[3 * i + 2] = rz;

            let eo = 9 * i;
            en_slice[eo] = -sl;
            en_slice[eo + 1] = -sp * cl;
            en_slice[eo + 2] = cp * cl;
            en_slice[eo + 3] = cl;
            en_slice[eo + 4] = -sp * sl;
            en_slice[eo + 5] = cp * sl;
            en_slice[eo + 6] = 0.0;
            en_slice[eo + 7] = cp;
            en_slice[eo + 8] = sp;

            let r2 = ry * ry + rx * rx;
            let mut z = rz;
            let mut zk = 0.0_f64;
            let mut ve = RE_WGS84;
            while (z - zk).abs() >= 1e-4 {
                zk = z;
                let sp_e = z / (r2 + z * z).sqrt();
                ve = RE_WGS84 / (1.0 - e2 * sp_e * sp_e).sqrt();
                z = rz + ve * e2 * sp_e;
            }
            r2_arr[i] = r2;
            z_over_r[i] = z / r2.sqrt();
            h_out[i] = (r2 + z * z).sqrt() - ve;
            i += 1;
        }

        for i in 0..cnt {
            let p = 3 * (off + i);
            let rx = ec_slice[3 * i];
            let ry = ec_slice[3 * i + 1];
            let rz = ec_slice[3 * i + 2];
            pos_rt[p] = if r2_arr[i] > 1e-12 {
                z_over_r[i].atan()
            } else if rz > 0.0 {
                PI_MRTK / 2.0
            } else {
                -PI_MRTK / 2.0
            };
            pos_rt[p + 1] = if r2_arr[i] > 1e-12 { ry.atan2(rx) } else { 0.0 };
            pos_rt[p + 2] = h_out[i];
        }
        off += cnt;
    }
}
