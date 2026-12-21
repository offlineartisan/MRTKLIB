use std::path::PathBuf;

use mrtklib_gedk::dsp::{
    coords_batch, ecef2pos, filter, lambda, lambda_reduction, lsq, pos2ecef, xyz2enu,
};
use mrtklib_gedk::ui::MrtkView;

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn read_f64(rel: &str) -> Vec<f64> {
    let bytes = std::fs::read(oracle_dir().join(rel)).expect("read f64");
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn assert_f64_exact(name: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let mut max_ulp: u64 = 0;
    let mut max_abs: f64 = 0.0;
    let mut mismatches = 0usize;
    let mut non_finite = 0usize;
    for (&g, &w) in got.iter().zip(want.iter()) {
        if !g.is_finite() {
            non_finite += 1;
        }
        let abs = (g - w).abs();
        if abs > max_abs {
            max_abs = abs;
        }
        let gb = g.to_bits();
        let wb = w.to_bits();
        if gb != wb {
            mismatches += 1;
            let ulp = if (gb >> 63) == (wb >> 63) {
                gb.abs_diff(wb)
            } else {
                (gb & 0x7fff_ffff_ffff_ffff).saturating_add(wb & 0x7fff_ffff_ffff_ffff)
            };
            if ulp > max_ulp {
                max_ulp = ulp;
            }
        }
    }
    eprintln!("[{name}] len={} max_abs={max_abs:.3e} max_ulp={max_ulp} mismatches={mismatches} non_finite={non_finite}", got.len());
    assert_eq!(non_finite, 0);
    assert_eq!(mismatches, 0, "{name}: expected 0 ULP bit-exact parity");
}

#[test]
fn ui_anchor_constructs() {
    let v = MrtkView::new("MRTKLIB", 24, 32, 4.5);
    assert_eq!(v.n_amb, 24);
    assert_eq!(v.n_states, 32);
}

#[test]
fn lambda_ils_12_and_24_exact() {
    for &n in &[12usize, 24] {
        let a = read_f64(&format!("inputs/lambda_{n}_a.bin"));
        let q = read_f64(&format!("inputs/lambda_{n}_Q.bin"));
        let mut z = vec![0.0_f64; n * n];
        assert_eq!(lambda_reduction(n, &q, &mut z), 0);
        assert_f64_exact(&format!("lambda_{n}_Z"), &z, &read_f64(&format!("golden/lambda_{n}_Z.bin")));

        let mut f = vec![0.0_f64; n * 2];
        let mut s = vec![0.0_f64; 2];
        assert_eq!(lambda(n, 2, &a, &q, &mut f, &mut s), 0);
        assert_f64_exact(&format!("lambda_{n}_F"), &f, &read_f64(&format!("golden/lambda_{n}_F.bin")));
        assert_f64_exact(&format!("lambda_{n}_s"), &s, &read_f64(&format!("golden/lambda_{n}_s.bin")));
    }
}

#[test]
fn kalman_filter_and_lsq_exact() {
    let mut x = read_f64("inputs/kf_32x16_x.bin");
    let mut p = read_f64("inputs/kf_32x16_P.bin");
    let h = read_f64("inputs/kf_32x16_H.bin");
    let v = read_f64("inputs/kf_32x16_v.bin");
    let r = read_f64("inputs/kf_32x16_R.bin");
    assert_eq!(filter(&mut x, &mut p, &h, &v, &r, 32, 16), 0);
    assert_f64_exact("kf_32x16_xp", &x, &read_f64("golden/kf_32x16_xp.bin"));
    assert_f64_exact("kf_32x16_Pp", &p, &read_f64("golden/kf_32x16_Pp.bin"));

    let a = read_f64("inputs/lsq_16x48_A.bin");
    let y = read_f64("inputs/lsq_16x48_y.bin");
    let mut lx = vec![0.0_f64; 16];
    let mut lq = vec![0.0_f64; 16 * 16];
    assert_eq!(lsq(&a, &y, 16, 48, &mut lx, &mut lq), 0);
    assert_f64_exact("lsq_16x48_x", &lx, &read_f64("golden/lsq_16x48_x.bin"));
    assert_f64_exact("lsq_16x48_Q", &lq, &read_f64("golden/lsq_16x48_Q.bin"));
}

#[test]
fn coords_geodetic_ecef_enu_exact() {
    let pos_in = read_f64("inputs/coords_pos_256.bin");
    let n = pos_in.len() / 3;
    let mut ecef = vec![0.0_f64; 3 * n];
    let mut pos_rt = vec![0.0_f64; 3 * n];
    let mut enu = vec![0.0_f64; 9 * n];
    for i in 0..n {
        let pin = [pos_in[3 * i], pos_in[3 * i + 1], pos_in[3 * i + 2]];
        let mut r = [0.0; 3];
        let mut pr = [0.0; 3];
        let mut e = [0.0; 9];
        pos2ecef(&pin, &mut r);
        ecef2pos(&r, &mut pr);
        xyz2enu(&pin, &mut e);
        ecef[3 * i..3 * i + 3].copy_from_slice(&r);
        pos_rt[3 * i..3 * i + 3].copy_from_slice(&pr);
        enu[9 * i..9 * i + 9].copy_from_slice(&e);
    }
    assert_f64_exact("coords_ecef_256", &ecef, &read_f64("golden/coords_ecef_256.bin"));
    assert_f64_exact("coords_pos_rt_256", &pos_rt, &read_f64("golden/coords_pos_rt_256.bin"));
    assert_f64_exact("coords_enu_256", &enu, &read_f64("golden/coords_enu_256.bin"));

    let mut ecef_b = vec![0.0_f64; 3 * n];
    let mut pos_rt_b = vec![0.0_f64; 3 * n];
    let mut enu_b = vec![0.0_f64; 9 * n];
    coords_batch(&pos_in, &mut ecef_b, &mut pos_rt_b, &mut enu_b, n);
    assert_f64_exact("coords_batch_ecef_256", &ecef_b, &read_f64("golden/coords_ecef_256.bin"));
    assert_f64_exact("coords_batch_pos_rt_256", &pos_rt_b, &read_f64("golden/coords_pos_rt_256.bin"));
    assert_f64_exact("coords_batch_enu_256", &enu_b, &read_f64("golden/coords_enu_256.bin"));
}
