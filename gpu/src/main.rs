//! Proposal 5: the scan on the GPU, one thread per trial, against the CPU's
//! exact scan. Usage: gaia-orbits-gpu EPOCH_CSV...

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use gaia_orbits::epoch::{self, Options};
use gaia_orbits::orbit::{Search, periodogram};
use gaia_orbits::speed::bench::{REF_EPOCH, compare};
use gaia_orbits::speed::table::Table;
use gaia_orbits::speed::{FIELDS, FIELDS1, Grid, Problem, Scratch, exact_fall, kepler, mean_anomaly, phases};

const GUARD: f64 = 1e-8;

fn main() -> Result<()> {
    let files: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let mut kernels = Vec::new();
    for (name, defs) in [
        ("f64 Kepler", vec![]),
        ("f32 Kepler", vec!["-DKEPLER_FLOAT".to_owned()]),
        ("f64 Kepler, first order", vec!["-DFIRST_ORDER".to_owned()]),
        ("f32 Kepler, first order", vec!["-DKEPLER_FLOAT".to_owned(), "-DFIRST_ORDER".to_owned()]),
    ] {
        let t = Instant::now();
        let opts = CompileOptions { arch: Some("compute_86"), options: defs, ..Default::default() };
        let ptx = compile_ptx_with_opts(include_str!("kernel.cu"), opts)?;
        let module = ctx.load_module(ptx)?;
        let f = module.load_function("scan")?;
        f.set_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 99 * 1024)?;
        kernels.push((name, f, name.contains("first")));
        eprintln!("compiled {name} in {:.2} s", t.elapsed().as_secs_f64());
    }
    let settings = Search::default();
    for path in files {
        let ccds = epoch::read(&path)?;
        let first = ccds.first().ok_or_else(|| anyhow::anyhow!("no observations"))?;
        let points = epoch::points(&ccds, first.ra0, first.dec0, Options::default());
        let search = periodogram(&points, REF_EPOCH)?;
        let periods = search.periods(settings.periods.0, settings.periods.1, settings.oversampling)?;
        let prob = Problem::new(&points, REF_EPOCH);
        let grid = Grid::uniform(periods.clone(), settings.eccentricities.clone(), settings.phases);
        let pp = grid.per_period();
        let n = grid.trials();
        println!("{}: {} points, {} transits, {n} trials", path.file_stem().unwrap_or_default().to_string_lossy(), prob.m, prob.transits());

        // CPU references: exact per CCD (lean Kepler, 1e-15), and the fast scan.
        let mut scratch = Scratch::new(prob.m);
        let (mut xs, mut ys) = (vec![0.0; prob.m], vec![0.0; prob.m]);
        let mut exact = Vec::with_capacity(n);
        for &p in &grid.periods {
            for (ei, &np) in grid.phases.iter().enumerate() {
                let e = grid.eccentricities[ei];
                let root = ((1.0 - e) * (1.0 + e)).sqrt();
                for j in 0..np {
                    let tp = Grid::periastron(p, j, np, prob.reference);
                    for r in 0..prob.m {
                        let (c, s) = kepler::cos_sin(mean_anomaly(prob.time[r], p, tp), e);
                        (xs[r], ys[r]) = (c - e, root * s);
                    }
                    exact.push(exact_fall(&prob, &xs, &ys, &mut scratch));
                }
            }
        }
        let tables: Vec<Table> = grid.eccentricities.iter().map(|&e| Table::new(e, 16_384)).collect();
        let t = Instant::now();
        let cpu = phases::scan(&prob, &grid, &tables);
        let cpu_secs = t.elapsed().as_secs_f64();
        println!("  CPU fast scan, 1 core: {cpu_secs:.3} s; {}", compare(&exact, &cpu, pp));

        // Inputs, field-major.
        let t_count = prob.transits();
        let mut sums0 = vec![0.0; FIELDS * t_count];
        let mut sums1 = vec![0.0; (FIELDS + FIELDS1) * t_count];
        for (t, s) in prob.sums.iter().enumerate() {
            for f in 0..FIELDS {
                sums0[f * t_count + t] = s[f];
                sums1[f * t_count + t] = s[f];
            }
        }
        for (t, s) in prob.sums1.iter().enumerate() {
            for f in 0..FIELDS1 {
                sums1[(FIELDS + f) * t_count + t] = s[f];
            }
        }
        let offsets: Vec<i32> = grid
            .phases
            .iter()
            .scan(0i32, |acc, &p| {
                let o = *acc;
                #[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
                {
                    *acc += p as i32;
                }
                Some(o)
            })
            .collect();
        #[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
        let phases_i: Vec<i32> = grid.phases.iter().map(|&p| p as i32).collect();
        for (name, f, first_order) in &kernels {
            let sums = if *first_order { &sums1 } else { &sums0 };
            let fields = if *first_order { FIELDS + FIELDS1 } else { FIELDS };
            let mut best = f64::INFINITY;
            let mut falls = Vec::new();
            for _ in 0..5 {
                let t = Instant::now();
                let (ds, dt) = (stream.clone_htod(sums)?, stream.clone_htod(&prob.group_time)?);
                let dp = stream.clone_htod(&grid.periods)?;
                let (de, dph, doff) = (stream.clone_htod(&grid.eccentricities)?, stream.clone_htod(&phases_i)?, stream.clone_htod(&offsets)?);
                let mut out = stream.alloc_zeros::<f64>(n)?;
                #[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
                let (ti, ni, nei, ppi) = (t_count as i32, n as i64, grid.eccentricities.len() as i32, pp as i32);
                #[allow(clippy::cast_possible_truncation)]
                let cfg = LaunchConfig {
                    grid_dim: (n.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: ((fields + 1) * t_count * 8) as u32,
                };
                let mut l = stream.launch_builder(f);
                l.arg(&ds).arg(&dt).arg(&ti).arg(&dp).arg(&ni).arg(&de).arg(&dph).arg(&doff).arg(&nei).arg(&ppi).arg(&prob.reference).arg(&GUARD).arg(&mut out);
                unsafe { l.launch(cfg)? };
                falls = stream.clone_dtoh(&out)?;
                best = best.min(t.elapsed().as_secs_f64());
            }
            let guarded = falls.iter().filter(|v| v.is_nan()).count();
            // Guarded trials: scored exactly on the CPU.
            let mut k = 0;
            for &p in &grid.periods {
                for (ei, &np) in grid.phases.iter().enumerate() {
                    for j in 0..np {
                        if falls[k].is_nan() {
                            falls[k] = exact[k];
                        }
                        let _ = (p, ei, j);
                        k += 1;
                    }
                }
            }
            println!(
                "  GPU {name}: {best:.4} s (best of 5, with transfers), {:.1}x the CPU core; {guarded} guarded; {}",
                cpu_secs / best,
                compare(&exact, &falls, pp)
            );
        }
    }
    Ok(())
}
