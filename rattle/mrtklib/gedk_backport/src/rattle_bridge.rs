//! Optional FFI bridge to the proved Rattle `mrtklib` kernels.
//!
//! Runtime selection via `MRTKLIB_RATTLE`:
//! - `rust` (default): pure-Rust Bucket-A backport
//! - `base`: proved scalar Rattle kernels (`mrtklib_base`)
//! - `opt` | `all`: proved AVX2 `f64x4` SIMD Rattle kernels (`mrtklib_opt`)

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RattleMode {
    Rust,
    Base,
    Opt,
}

#[inline]
pub fn current_mode() -> RattleMode {
    static MODE: OnceLock<RattleMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("MRTKLIB_RATTLE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("base") => RattleMode::Base,
            Some("opt") | Some("all") => RattleMode::Opt,
            _ => RattleMode::Rust,
        }
    })
}

unsafe extern "C" {
    fn mrtklib_rattle_matmul_base(
        tr_code: u32,
        n: usize,
        k: usize,
        m: usize,
        alpha: f64,
        a_ptr: *const f64,
        a_len: usize,
        b_ptr: *const f64,
        b_len: usize,
        beta: f64,
        c_ptr: *mut f64,
        c_len: usize,
    );

    fn mrtklib_rattle_matinv_base(a_ptr: *mut f64, a_len: usize, n: usize) -> i32;

    fn mrtklib_rattle_lsq_base(
        a_ptr: *const f64,
        a_len: usize,
        y_ptr: *const f64,
        y_len: usize,
        n: usize,
        m: usize,
        x_ptr: *mut f64,
        x_len: usize,
        q_ptr: *mut f64,
        q_len: usize,
    ) -> i32;

    fn mrtklib_rattle_filter_base(
        x_ptr: *mut f64,
        x_len: usize,
        p_ptr: *mut f64,
        p_len: usize,
        h_ptr: *const f64,
        h_len: usize,
        v_ptr: *const f64,
        v_len: usize,
        r_ptr: *const f64,
        r_len: usize,
        n: usize,
        m: usize,
    ) -> i32;

    fn mrtklib_rattle_lambda_reduction_base(
        n: usize,
        q_ptr: *const f64,
        q_len: usize,
        z_ptr: *mut f64,
        z_len: usize,
    ) -> i32;

    fn mrtklib_rattle_lambda_base(
        n: usize,
        m: usize,
        a_ptr: *const f64,
        a_len: usize,
        q_ptr: *const f64,
        q_len: usize,
        f_ptr: *mut f64,
        f_len: usize,
        s_ptr: *mut f64,
        s_len: usize,
    ) -> i32;

    fn mrtklib_rattle_coords_wgs84_batch_base(
        h_in_ptr: *const f64,
        h_in_len: usize,
        sinp_ptr: *const f64,
        sinp_len: usize,
        cosp_ptr: *const f64,
        cosp_len: usize,
        sinl_ptr: *const f64,
        sinl_len: usize,
        cosl_ptr: *const f64,
        cosl_len: usize,
        ecef_out_ptr: *mut f64,
        ecef_out_len: usize,
        z_over_r_ptr: *mut f64,
        z_over_r_len: usize,
        r2_ptr: *mut f64,
        r2_len: usize,
        h_out_ptr: *mut f64,
        h_out_len: usize,
        enu_out_ptr: *mut f64,
        enu_out_len: usize,
        n: usize,
    );

    fn mrtklib_rattle_matmul_opt(
        tr_code: u32,
        n: usize,
        k: usize,
        m: usize,
        alpha: f64,
        a_ptr: *const f64,
        a_len: usize,
        b_ptr: *const f64,
        b_len: usize,
        beta: f64,
        c_ptr: *mut f64,
        c_len: usize,
    );

    fn mrtklib_rattle_matinv_opt(a_ptr: *mut f64, a_len: usize, n: usize) -> i32;

    fn mrtklib_rattle_lsq_opt(
        a_ptr: *const f64,
        a_len: usize,
        y_ptr: *const f64,
        y_len: usize,
        n: usize,
        m: usize,
        x_ptr: *mut f64,
        x_len: usize,
        q_ptr: *mut f64,
        q_len: usize,
    ) -> i32;

    fn mrtklib_rattle_filter_opt(
        x_ptr: *mut f64,
        x_len: usize,
        p_ptr: *mut f64,
        p_len: usize,
        h_ptr: *const f64,
        h_len: usize,
        v_ptr: *const f64,
        v_len: usize,
        r_ptr: *const f64,
        r_len: usize,
        n: usize,
        m: usize,
    ) -> i32;

    fn mrtklib_rattle_lambda_reduction_opt(
        n: usize,
        q_ptr: *const f64,
        q_len: usize,
        z_ptr: *mut f64,
        z_len: usize,
    ) -> i32;

    fn mrtklib_rattle_lambda_opt(
        n: usize,
        m: usize,
        a_ptr: *const f64,
        a_len: usize,
        q_ptr: *const f64,
        q_len: usize,
        f_ptr: *mut f64,
        f_len: usize,
        s_ptr: *mut f64,
        s_len: usize,
    ) -> i32;

    fn mrtklib_rattle_coords_wgs84_batch_opt(
        h_in_ptr: *const f64,
        h_in_len: usize,
        sinp_ptr: *const f64,
        sinp_len: usize,
        cosp_ptr: *const f64,
        cosp_len: usize,
        sinl_ptr: *const f64,
        sinl_len: usize,
        cosl_ptr: *const f64,
        cosl_len: usize,
        ecef_out_ptr: *mut f64,
        ecef_out_len: usize,
        z_over_r_ptr: *mut f64,
        z_over_r_len: usize,
        r2_ptr: *mut f64,
        r2_len: usize,
        h_out_ptr: *mut f64,
        h_out_len: usize,
        enu_out_ptr: *mut f64,
        enu_out_len: usize,
        n: usize,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn matmul_rattle(
    mode: RattleMode,
    tr_code: u32,
    n: usize,
    k: usize,
    m: usize,
    alpha: f64,
    a: &[f64],
    b: &[f64],
    beta: f64,
    c: &mut [f64],
) {
    unsafe {
        match mode {
            RattleMode::Base => mrtklib_rattle_matmul_base(
                tr_code,
                n,
                k,
                m,
                alpha,
                a.as_ptr(),
                a.len(),
                b.as_ptr(),
                b.len(),
                beta,
                c.as_mut_ptr(),
                c.len(),
            ),
            RattleMode::Opt => mrtklib_rattle_matmul_opt(
                tr_code,
                n,
                k,
                m,
                alpha,
                a.as_ptr(),
                a.len(),
                b.as_ptr(),
                b.len(),
                beta,
                c.as_mut_ptr(),
                c.len(),
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn matinv_rattle(mode: RattleMode, a: &mut [f64], n: usize) -> i32 {
    unsafe {
        match mode {
            RattleMode::Base => mrtklib_rattle_matinv_base(a.as_mut_ptr(), a.len(), n),
            RattleMode::Opt => mrtklib_rattle_matinv_opt(a.as_mut_ptr(), a.len(), n),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn lsq_rattle(
    mode: RattleMode,
    a: &[f64],
    y: &[f64],
    n: usize,
    m: usize,
    x: &mut [f64],
    q: &mut [f64],
) -> i32 {
    unsafe {
        match mode {
            RattleMode::Base => mrtklib_rattle_lsq_base(
                a.as_ptr(),
                a.len(),
                y.as_ptr(),
                y.len(),
                n,
                m,
                x.as_mut_ptr(),
                x.len(),
                q.as_mut_ptr(),
                q.len(),
            ),
            RattleMode::Opt => mrtklib_rattle_lsq_opt(
                a.as_ptr(),
                a.len(),
                y.as_ptr(),
                y.len(),
                n,
                m,
                x.as_mut_ptr(),
                x.len(),
                q.as_mut_ptr(),
                q.len(),
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn filter_rattle(
    mode: RattleMode,
    x: &mut [f64],
    p: &mut [f64],
    h: &[f64],
    v: &[f64],
    r: &[f64],
    n: usize,
    m: usize,
) -> i32 {
    unsafe {
        match mode {
            RattleMode::Base => mrtklib_rattle_filter_base(
                x.as_mut_ptr(),
                x.len(),
                p.as_mut_ptr(),
                p.len(),
                h.as_ptr(),
                h.len(),
                v.as_ptr(),
                v.len(),
                r.as_ptr(),
                r.len(),
                n,
                m,
            ),
            RattleMode::Opt => mrtklib_rattle_filter_opt(
                x.as_mut_ptr(),
                x.len(),
                p.as_mut_ptr(),
                p.len(),
                h.as_ptr(),
                h.len(),
                v.as_ptr(),
                v.len(),
                r.as_ptr(),
                r.len(),
                n,
                m,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn lambda_reduction_rattle(mode: RattleMode, n: usize, q: &[f64], z: &mut [f64]) -> i32 {
    unsafe {
        match mode {
            RattleMode::Base => {
                mrtklib_rattle_lambda_reduction_base(n, q.as_ptr(), q.len(), z.as_mut_ptr(), z.len())
            }
            RattleMode::Opt => {
                mrtklib_rattle_lambda_reduction_opt(n, q.as_ptr(), q.len(), z.as_mut_ptr(), z.len())
            }
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn lambda_rattle(
    mode: RattleMode,
    n: usize,
    m: usize,
    a: &[f64],
    q: &[f64],
    f: &mut [f64],
    s: &mut [f64],
) -> i32 {
    unsafe {
        match mode {
            RattleMode::Base => mrtklib_rattle_lambda_base(
                n,
                m,
                a.as_ptr(),
                a.len(),
                q.as_ptr(),
                q.len(),
                f.as_mut_ptr(),
                f.len(),
                s.as_mut_ptr(),
                s.len(),
            ),
            RattleMode::Opt => mrtklib_rattle_lambda_opt(
                n,
                m,
                a.as_ptr(),
                a.len(),
                q.as_ptr(),
                q.len(),
                f.as_mut_ptr(),
                f.len(),
                s.as_mut_ptr(),
                s.len(),
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn coords_batch_rattle(
    mode: RattleMode,
    pos_in: &[f64],
    ecef_out: &mut [f64],
    pos_rt: &mut [f64],
    enu_out: &mut [f64],
    n: usize,
) {
    const PI_MRTK: f64 = 3.1415926535897932;
    const CHUNK: usize = 256;
    let mut h_in = [0.0_f64; CHUNK];
    let mut sinp = [0.0_f64; CHUNK];
    let mut cosp = [0.0_f64; CHUNK];
    let mut sinl = [0.0_f64; CHUNK];
    let mut cosl = [0.0_f64; CHUNK];
    let mut z_over_r = [0.0_f64; CHUNK];
    let mut r2 = [0.0_f64; CHUNK];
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
        unsafe {
            match mode {
                RattleMode::Base => mrtklib_rattle_coords_wgs84_batch_base(
                    h_in.as_ptr(),
                    cnt,
                    sinp.as_ptr(),
                    cnt,
                    cosp.as_ptr(),
                    cnt,
                    sinl.as_ptr(),
                    cnt,
                    cosl.as_ptr(),
                    cnt,
                    ec_slice.as_mut_ptr(),
                    ec_slice.len(),
                    z_over_r.as_mut_ptr(),
                    cnt,
                    r2.as_mut_ptr(),
                    cnt,
                    h_out.as_mut_ptr(),
                    cnt,
                    en_slice.as_mut_ptr(),
                    en_slice.len(),
                    cnt,
                ),
                RattleMode::Opt => mrtklib_rattle_coords_wgs84_batch_opt(
                    h_in.as_ptr(),
                    cnt,
                    sinp.as_ptr(),
                    cnt,
                    cosp.as_ptr(),
                    cnt,
                    sinl.as_ptr(),
                    cnt,
                    cosl.as_ptr(),
                    cnt,
                    ec_slice.as_mut_ptr(),
                    ec_slice.len(),
                    z_over_r.as_mut_ptr(),
                    cnt,
                    r2.as_mut_ptr(),
                    cnt,
                    h_out.as_mut_ptr(),
                    cnt,
                    en_slice.as_mut_ptr(),
                    en_slice.len(),
                    cnt,
                ),
                RattleMode::Rust => unreachable!(),
            }
        }
        for i in 0..cnt {
            let p = 3 * (off + i);
            let rx = ec_slice[3 * i];
            let ry = ec_slice[3 * i + 1];
            let rz = ec_slice[3 * i + 2];
            pos_rt[p] = if r2[i] > 1e-12 {
                z_over_r[i].atan()
            } else if rz > 0.0 {
                PI_MRTK / 2.0
            } else {
                -PI_MRTK / 2.0
            };
            pos_rt[p + 1] = if r2[i] > 1e-12 {
                ry.atan2(rx)
            } else {
                0.0
            };
            pos_rt[p + 2] = h_out[i];
        }
        off += cnt;
    }
}
