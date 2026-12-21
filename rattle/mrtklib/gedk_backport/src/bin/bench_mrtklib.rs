use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use mrtklib_gedk::dsp::{coords_batch, filter, lambda, lsq};

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn read_f64(rel: &str) -> Vec<f64> {
    let bytes = std::fs::read(oracle_dir().join(rel)).expect("read f64");
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn measure<F: FnMut() -> f64>(iters: usize, mut f: F) -> (f64, f64) {
    let mut sink = 0.0;
    for _ in 0..5 {
        sink += f();
    }
    black_box(sink);
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let v = f();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        black_box(v);
        samples.push(dt);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (samples[samples.len() / 2], samples[(samples.len() * 95) / 100])
}

fn main() {
    let a12 = read_f64("inputs/lambda_12_a.bin");
    let q12 = read_f64("inputs/lambda_12_Q.bin");
    let a24 = read_f64("inputs/lambda_24_a.bin");
    let q24 = read_f64("inputs/lambda_24_Q.bin");

    let kf_x0 = read_f64("inputs/kf_32x16_x.bin");
    let kf_p0 = read_f64("inputs/kf_32x16_P.bin");
    let kf_h = read_f64("inputs/kf_32x16_H.bin");
    let kf_v = read_f64("inputs/kf_32x16_v.bin");
    let kf_r = read_f64("inputs/kf_32x16_R.bin");

    let lsq_a = read_f64("inputs/lsq_16x48_A.bin");
    let lsq_y = read_f64("inputs/lsq_16x48_y.bin");
    let pos_in = read_f64("inputs/coords_pos_256.bin");

    let mut f12 = vec![0.0_f64; 24];
    let mut s12 = vec![0.0_f64; 2];
    let mut f24 = vec![0.0_f64; 48];
    let mut s24 = vec![0.0_f64; 2];
    let mut kf_x = kf_x0.clone();
    let mut kf_p = kf_p0.clone();
    let mut lsq_x = vec![0.0_f64; 16];
    let mut lsq_q = vec![0.0_f64; 256];

    let (m_l12, p_l12) = measure(100, || {
        lambda(12, 2, &a12, &q12, &mut f12, &mut s12);
        s12[0]
    });
    let (m_l24, p_l24) = measure(80, || {
        lambda(24, 2, &a24, &q24, &mut f24, &mut s24);
        s24[0]
    });
    let (m_kf, p_kf) = measure(80, || {
        kf_x.copy_from_slice(&kf_x0);
        kf_p.copy_from_slice(&kf_p0);
        filter(&mut kf_x, &mut kf_p, &kf_h, &kf_v, &kf_r, 32, 16);
        kf_x[0]
    });
    let (m_lsq, p_lsq) = measure(100, || {
        lsq(&lsq_a, &lsq_y, 16, 48, &mut lsq_x, &mut lsq_q);
        lsq_x[0]
    });
    let mut ecef_buf = vec![0.0_f64; 3 * 256];
    let mut pos_rt_buf = vec![0.0_f64; 3 * 256];
    let mut enu_buf = vec![0.0_f64; 9 * 256];
    let (m_crd, p_crd) = measure(100, || {
        coords_batch(&pos_in, &mut ecef_buf, &mut pos_rt_buf, &mut enu_buf, 256);
        let mut acc = 0.0;
        for i in 0..256 {
            acc += pos_rt_buf[3 * i] + enu_buf[9 * i];
        }
        acc
    });

    let sum = m_l12 + m_l24 + m_kf + m_lsq + m_crd;
    println!("lambda_12:       median={m_l12:.2} us p95={p_l12:.2} us");
    println!("lambda_24:       median={m_l24:.2} us p95={p_l24:.2} us");
    println!("kf_32x16:        median={m_kf:.2} us p95={p_kf:.2} us");
    println!("lsq_16x48:       median={m_lsq:.2} us p95={p_lsq:.2} us");
    println!("coords_256:      median={m_crd:.2} us p95={p_crd:.2} us");
    println!("end_to_end_sum:  median={sum:.2} us");
}
