use std::collections::{HashMap, HashSet};

use gaia_orbits::output::{model_of, resumable};
use std::io::Write;
use std::path::PathBuf;

use anyhow::{Result, bail};
use gaia_orbits::epoch::{self, Options};
use gaia_orbits::orbit::{self, Search};
use rustellar::orbit::Motion;
use gaia_orbits::reproduce::{self, NAMES};

const USAGE: &str = "usage:
  gaia-orbits reproduce SAMPLE_CSV EPOCH_DIR OUT_CSV [--per-transit] [--excess-noise] [--dr4]
  gaia-orbits orbit IDS_CSV EPOCH_DIR OUT_CSV [--max-period DAYS] [--starts N] [--trial-starts N] [--threads N] [--exact-scan] [--no-jitter] [--dr4] [--dr4-date-cut] [--nss-flags DIR --nss NSS_CSV [--nss-type TYPE] [--dr4-errors] [--rv-from CSV[,CSV]]]
  gaia-orbits at-solutions NSS_CSV EPOCH_DIR OUT_CSV [--dr4] [--dr4-date-cut] [--nss-flags DIR] [--no-jitter] [--nss-type TYPE] [--dr4-errors --nss NSS_CSV] [--rv-from CSV[,CSV]]
  gaia-orbits inject NSS_CSV EPOCH_DIR OUT_CSV --nss-flags DIR --nss NSS_CSV [--nss-type TYPE] [--seeds K] [--limit N] [--local] [--starts N] [--trial-starts N] [--threads N] [--null] [--no-jitter] [--dr4-errors] [--rv-from CSV[,CSV]]

orbit, at-solutions and inject append to an OUT_CSV that exists (same
header), skipping what it already holds: a stopped run resumes where it
ended. Remove OUT_CSV to start again.
  gaia-orbits speed EPOCH_CSV... [--guard G] [--simd EXACT SERIES] [--table N]
  gaia-orbits kepler-accuracy";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("reproduce") if args.len() >= 4 => reproduce_command(&args[1..]),
        Some("orbit") if args.len() >= 4 => orbit_command(&args[1..]),
        Some("at-solutions") if args.len() >= 4 => at_solutions(&args[1..]),
        Some("inject") if args.len() >= 4 => inject_command(&args[1..]),
        Some("speed") if args.len() >= 2 => speed_command(&args[1..]),
        Some("phases") if args.len() >= 3 => {
            let threads = args.get(3).map_or(Ok(16), |t| t.parse())?;
            gaia_orbits::speed::phases::run(std::path::Path::new(&args[1]), args[2].parse()?, threads)
        }
        Some("throughput") if args.len() >= 3 => throughput_command(&args[1..]),
        Some("scan-throughput") if args.len() >= 3 => scan_throughput(&args[1..]),
        Some("crate-scan") if args.len() >= 2 => crate_scan(&args[1..]),
        Some("kepler-accuracy") => {
            gaia_orbits::speed::bench::kepler_accuracy(&Search::default().eccentricities);
            Ok(())
        }
        _ => bail!(USAGE),
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// The median and the scaled median absolute deviation.
fn robust(v: &[f64]) -> (f64, f64) {
    let m = median(v.to_vec());
    (m, 1.4826 * median(v.iter().map(|x| (x - m).abs()).collect()))
}

/// Radial velocities by source from `--rv-from` CSVs, as
/// `scripts/reproduce_nss.py --rv-from` takes them: each file's
/// `rv_used_in_astrometry` (an NSS table) or `radial_velocity`
/// (gaia_source), the first file with a value for a source winning, and
/// within a file its first row with one.
fn rv_fallback(paths: &str) -> Result<HashMap<String, f64>> {
    let mut rv = HashMap::new();
    for path in paths.split(',') {
        let mut reader = csv::Reader::from_path(path)?;
        let header = reader.headers()?.clone();
        let source = header.iter().position(|h| h == "source_id").ok_or_else(|| anyhow::anyhow!("{path}: no source_id"))?;
        let col = header
            .iter()
            .position(|h| h == "rv_used_in_astrometry")
            .or_else(|| header.iter().position(|h| h == "radial_velocity"))
            .ok_or_else(|| anyhow::anyhow!("{path}: no rv_used_in_astrometry or radial_velocity"))?;
        let mut here = HashMap::new();
        for record in reader.records() {
            let r = record?;
            if let Some(v) = r[col].parse::<f64>().ok().filter(|v| v.is_finite()) {
                here.entry(r[source].to_owned()).or_insert(v);
            }
        }
        for (k, v) in here {
            rv.entry(k).or_insert(v);
        }
    }
    Ok(rv)
}

fn reproduce_command(args: &[String]) -> Result<()> {
    let (sample, dir, out) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]), PathBuf::from(&args[2]));
    let options = Options {
        dr4: args.iter().any(|a| a == "--dr4"),
        dr4_date_cut: args.iter().any(|a| a == "--dr4-date-cut"),
        per_transit: args.iter().any(|a| a == "--per-transit"),
        excess_noise: args.iter().any(|a| a == "--excess-noise"),
        preselected: false,
        barycentric: false,
        perspective: None,
    };
    let catalogue = reproduce::read_catalogue(&sample)?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(&out)?);
    write!(file, "source_id,points,reduced_chi2")?;
    for n in NAMES {
        write!(file, ",{n},{n}_error,{n}_catalogue,{n}_catalogue_error,{n}_pull")?;
    }
    writeln!(file)?;
    let mut pulls: [Vec<f64>; 5] = Default::default();
    let mut ratios: [Vec<f64>; 5] = Default::default();
    let mut chi2 = Vec::new();
    let (mut done, mut skipped) = (0, 0);
    for c in &catalogue {
        let path = dir.join(format!("{}.csv", c.source_id));
        if !path.exists() {
            skipped += 1;
            continue;
        }
        let ccds = epoch::read(&path)?;
        let points = epoch::points(&ccds, c.ra, c.dec, options);
        let s = match reproduce::solve(&points, c.ref_epoch) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{}: {e}", c.source_id);
                skipped += 1;
                continue;
            }
        };
        write!(file, "{},{},{}", c.source_id, s.points, s.reduced_chi_squared())?;
        chi2.push(s.reduced_chi_squared());
        for k in 0..5 {
            let pull = (s.values[k] - c.values[k]) / c.errors[k];
            write!(file, ",{},{},{},{},{}", s.values[k], s.errors[k], c.values[k], c.errors[k], pull)?;
            pulls[k].push(pull);
            ratios[k].push(s.errors[k] / c.errors[k]);
        }
        writeln!(file)?;
        done += 1;
    }
    println!("{done} sources fitted, {skipped} skipped; options {options:?}");
    println!("reduced chi2: median {:.3}", median(chi2));
    println!("{:>9} {:>12} {:>12} {:>16}", "", "median pull", "pull scatter", "error / catalogue");
    for k in 0..5 {
        let (m, s) = robust(&pulls[k]);
        println!("{:>9} {m:>12.3} {s:>12.3} {:>16.3}", NAMES[k], median(ratios[k].clone()));
    }
    Ok(())
}

/// DR4's reference epoch, Julian years.
const REF_EPOCH: f64 = 2017.5;

/// The DR4 exoplanet pipeline's periods, days (Sahlmann et al. 2026, Sect. 3.3).
const DR4_PERIODS: (f64, f64) = (1.0, 50_000.0);

/// How `orbit` and `at-solutions` turn a source's CCDs into measurements:
/// every CCD AGIS used; or with `--dr4` the DR4 pipeline's published
/// selection (`--dr4-date-cut` adding its cut before 2014 November 29); or
/// with `--nss-flags DIR` exactly the CCDs a DR4 solution used (its
/// EPOCH_FLAGS_NSS), one measurement per transit. The solution is the first
/// row of `--nss NSS_CSV` of type `--nss-type TYPE` (default: the first
/// Orbital or OrbitalAlternative), else the flags file's first such.
///
/// In both DR4 modes the times are barycentric and, where the `--nss` row
/// gives the radial velocity it assumed, the perspective acceleration is
/// removed before binning, as the DR4 pipelines do; with these the published
/// chi^2 and BIC of every DR4 orbit are reproduced (`scripts/reproduce_nss.py`).
/// The exoplanet pipeline does not rescale errors by the TUWE (Sahlmann et
/// al. 2026, Sect. 3.3.1), and neither does this by default.
///
/// With `--dr4-errors` each transit's error is the binary pipeline's
/// (Arenou et al. 2026, Sects. 2.3 and 2.5.2): times the solution's `tuwe`
/// where it is flagged `tuwe_uncertainty_rescaled`, and its published
/// `astrometric_jitter` added in quadrature. Fitted with `--no-jitter`, the
/// objective is then that pipeline's own chi^2 with its own weights, at
/// which every published binary solution is stationary
/// (`scripts/stationarity.py`).
struct Selection {
    options: Options,
    dr4_errors: bool,
    flags: Option<PathBuf>,
    solutions: std::collections::HashMap<String, Chosen>,
}

/// The `--nss` solution chosen for a source.
struct Chosen {
    kind: String,
    perspective: Option<epoch::Perspective>,
    /// The TUWE where the errors were rescaled, else 1.
    error_scale: f64,
    /// The published jitter, mas (0 where none).
    jitter: f64,
}

impl Selection {
    fn from_args(args: &[String]) -> Result<Self> {
        let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
        let flags = value("--nss-flags").map(PathBuf::from);
        let dr4 = args.iter().any(|a| a == "--dr4");
        let options = Options {
            dr4,
            per_transit: dr4 || flags.is_some(),
            dr4_date_cut: args.iter().any(|a| a == "--dr4-date-cut"),
            preselected: flags.is_some(),
            excess_noise: false,
            barycentric: dr4 || flags.is_some(),
            perspective: None,
        };
        let wanted = value("--nss-type");
        let mut solutions = std::collections::HashMap::new();
        if let Some(nss) = value("--nss") {
            let mut reader = csv::Reader::from_path(&nss)?;
            let header = reader.headers()?.clone();
            let col = |name: &str| header.iter().position(|h| h == name).ok_or_else(|| anyhow::anyhow!("no {name} column"));
            let (source, kind) = (col("source_id")?, col("solution_type")?);
            let (rv, plx, pmra, pmdec) = (col("rv_used_in_astrometry").ok(), col("parallax")?, col("pmra")?, col("pmdec")?);
            // A table with no radial velocity (nss_multiple_orbits) takes
            // its sources' from --rv-from, as scripts/reproduce_nss.py does;
            // a table with the column keeps its own, an empty one meaning
            // none was used.
            let fallback = match (rv, value("--rv-from")) {
                (None, Some(paths)) => rv_fallback(&paths)?,
                _ => HashMap::new(),
            };
            let (tuwe, rescaled, jitter) = (col("tuwe").ok(), col("tuwe_uncertainty_rescaled").ok(), col("astrometric_jitter").ok());
            for record in reader.records() {
                let r = record?;
                let ok = match &wanted {
                    Some(t) => r[kind] == **t,
                    None => matches!(&r[kind], "Orbital" | "OrbitalAlternative"),
                };
                if !ok || solutions.contains_key(&r[source]) {
                    continue;
                }
                let num = |i: usize| r[i].parse::<f64>().ok().filter(|v| v.is_finite());
                let radial = rv.and_then(num).or_else(|| fallback.get(&r[source]).copied());
                let perspective = match (radial, num(plx), num(pmra), num(pmdec)) {
                    (Some(radial_velocity), Some(parallax), Some(pmra), Some(pmdec)) => {
                        Some(epoch::Perspective { radial_velocity, parallax, pmra, pmdec })
                    }
                    _ => None,
                };
                let flagged = rescaled.is_some_and(|i| matches!(r[i].to_ascii_lowercase().as_str(), "true" | "1"));
                let error_scale = if flagged { tuwe.and_then(num).ok_or_else(|| anyhow::anyhow!("{}: rescaled without a tuwe", &r[source]))? } else { 1.0 };
                let jitter = jitter.and_then(num).unwrap_or(0.0);
                solutions.insert(r[source].to_owned(), Chosen { kind: r[kind].to_owned(), perspective, error_scale, jitter });
            }
        }
        let dr4_errors = args.iter().any(|a| a == "--dr4-errors");
        if dr4_errors && solutions.is_empty() {
            bail!("--dr4-errors needs --nss");
        }
        Ok(Self { options, dr4_errors, flags, solutions })
    }

    /// The measurements of `source` for the solution of type `solution`
    /// (else the `--nss` file's), or why there are none.
    fn points(&self, source: &str, solution: Option<&str>, ccds: &[epoch::Ccd]) -> Result<Option<epoch::Points>, String> {
        let Some(first) = ccds.first() else { return Err("no usable observations".into()) };
        let (ra, dec) = (first.ra0, first.dec0);
        let chosen = self.solutions.get(source);
        let mut options = self.options;
        if options.barycentric {
            options.perspective = chosen.and_then(|c| c.perspective);
        }
        let Some(dir) = &self.flags else { return Ok(Some(epoch::points(ccds, ra, dec, options))) };
        let solution = solution.or_else(|| chosen.map(|c| c.kind.as_str()));
        let path = dir.join(format!("{source}.csv"));
        if !path.exists() {
            return Ok(None);
        }
        let Some(usage) = epoch::read_nss_flags(&path, solution).map_err(|e| e.to_string())? else { return Ok(None) };
        let mut points = epoch::points(&epoch::nss_selection(ccds, &usage), ra, dec, options);
        if self.dr4_errors {
            let c = chosen.ok_or_else(|| format!("{source}: no --nss solution for --dr4-errors"))?;
            for e in &mut points.error {
                *e = (*e * c.error_scale).hypot(c.jitter);
            }
        }
        Ok(Some(points))
    }
}

/// `ln L` on our data of each archive solution (Orbital or
/// OrbitalAlternative rows of `NSS_CSV`, or those of `--nss-type`, the
/// first per source) with an epoch file: the jitter and linear parameters
/// fitted at the archive's periods, eccentricities and times of periastron
/// (days from the reference epoch), on the motion and with the orbits of
/// its model (an acceleration or a jerk under the orbit; two orbits for
/// OrbitalAlternativeMultiple, from `period2`, `eccentricity2`,
/// `t_periastron2`); then the local ascent from there.
fn at_solutions(args: &[String]) -> Result<()> {
    let (nss, dir, out) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]), PathBuf::from(&args[2]));
    let jitter = !args.iter().any(|a| a == "--no-jitter");
    let selection = Selection::from_args(args)?;
    let mut reader = csv::Reader::from_path(&nss)?;
    let header = reader.headers()?.clone();
    let col = |name: &str| header.iter().position(|h| h == name).ok_or_else(|| anyhow::anyhow!("no {name} column"));
    let (id, kind, period, e, tp) = (col("source_id")?, col("solution_type")?, col("period")?, col("eccentricity")?, col("t_periastron")?);
    let second = (col("period2").ok(), col("eccentricity2").ok(), col("t_periastron2").ok());
    let (mut file, done) = resumable(
        &out,
        "source_id,points,ln_l_archive_orbit,ln_l_ascended,period_ascended,eccentricity_ascended,t_periastron_ascended,\
         period2_ascended,eccentricity2_ascended,t_periastron2_ascended",
        1,
    )?;
    let mut seen = HashSet::new();
    let offset = (REF_EPOCH - gaia_orbits::epoch::TIME_ZERO_YEAR) * gaia_orbits::epoch::DAYS_PER_YEAR;
    for record in reader.records() {
        let r = record?;
        let wanted = match args.iter().position(|a| a == "--nss-type").and_then(|i| args.get(i + 1)) {
            Some(t) => r[kind] == **t,
            None => matches!(&r[kind], "Orbital" | "OrbitalAlternative"),
        };
        if !wanted || !seen.insert(r[id].to_owned()) || done.contains(&r[id]) {
            continue;
        }
        let path = dir.join(format!("{}.csv", &r[id]));
        let (Ok(p), Ok(ecc), Ok(t)) = (r[period].parse::<f64>(), r[e].parse::<f64>(), r[tp].parse::<f64>()) else {
            continue;
        };
        let (motion, count) = model_of(&r[kind]);
        let mut orbits = vec![(p, ecc, t + offset)];
        if count == 2 {
            let get = |c: Option<usize>| c.and_then(|i| r[i].parse::<f64>().ok());
            let (Some(p2), Some(e2), Some(t2)) = (get(second.0), get(second.1), get(second.2)) else {
                eprintln!("{}: no second orbit", &r[id]);
                continue;
            };
            orbits.push((p2, e2, t2 + offset));
        }
        if !path.exists() {
            continue;
        }
        let ccds = epoch::read(&path)?;
        let points = match selection.points(&r[id], Some(&r[kind]), &ccds) {
            Ok(Some(points)) => points,
            Ok(None) => {
                eprintln!("{}: no flags", &r[id]);
                continue;
            }
            Err(err) => {
                eprintln!("{}: {err}", &r[id]);
                continue;
            }
        };
        // DR4 gives e = 0 for some; the ascent starts just inside (0, 1).
        match orbit::ascent_from(&points, REF_EPOCH, jitter, motion, &orbits, DR4_PERIODS) {
            Ok(a) => {
                let (p1, e1, t1) = a.orbits[0];
                let (p2, e2, t2) = a.orbits.get(1).map_or((f64::NAN, f64::NAN, f64::NAN), |o| (o.0, o.1, o.2 - offset));
                writeln!(
                    file,
                    "{},{},{},{},{p1},{e1},{},{p2},{e2},{t2}",
                    &r[id],
                    points.len(),
                    a.start,
                    a.end,
                    t1 - offset
                )?;
                file.flush()?;
            }
            Err(err) => eprintln!("{}: {err}", &r[id]),
        }
    }
    Ok(())
}

/// Injection and recovery on the real observations: for each archive
/// solution of `NSS_CSV` of `--nss-type` (default OrbitalAlternative; the
/// first per source) with an epoch file, `--seeds` simulations of that
/// solution's orbits and astrometry at its own transits (times, scan
/// angles, parallax factors and errors, noise with its jitter), each fitted
/// as `orbit` fits the real data, with the same model. The orbits are the
/// published Thiele-Innes constants, or for the binary pipeline's solutions
/// (which publish Campbell elements only) the constants of the published
/// Campbell elements (rustellar's `from_campbell`, the same convention:
/// DR4's own constants for OrbitalAlternative are reproduced to 3e-13 of
/// their errors). With `--dr4-errors` the errors already hold the published
/// jitter, so none is added. With `--null` the orbits are left out (noise
/// about the motion alone), for the false-positive rate. Writes the truth,
/// the fit and its errors, the solution's published `significance` and the
/// data's time span.
/// The search's starts from `--starts N` (periodogram peaks) and
/// `--trial-starts N` (highest distinct trials; 0 for peaks only), for the
/// checks of the search (scripts/search_checks.sh). The defaults are
/// [`Search::default`]'s.
fn start_flags(args: &[String], settings: &mut Search) -> Result<()> {
    let value = |name: &str| args.iter().position(|a| a == name).map(|i| args.get(i + 1).ok_or_else(|| anyhow::anyhow!(USAGE)));
    if let Some(v) = value("--starts") {
        settings.starts = v?.parse()?;
    }
    if let Some(v) = value("--trial-starts") {
        settings.trial_starts = v?.parse()?;
    }
    Ok(())
}

fn inject_command(args: &[String]) -> Result<()> {
    let (nss, dir, out) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]), PathBuf::from(&args[2]));
    let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let seeds: u64 = value("--seeds").map_or(Ok(2), |v| v.parse())?;
    let limit: usize = value("--limit").map_or(Ok(usize::MAX), |v| v.parse())?;
    let kind_wanted = value("--nss-type").map_or("OrbitalAlternative", String::as_str).to_owned();
    let null = args.iter().any(|a| a == "--null");
    let (motion, count) = model_of(&kind_wanted);
    let mut settings = Search::default();
    settings.local = args.iter().any(|a| a == "--local");
    settings.jitter = !args.iter().any(|a| a == "--no-jitter");
    settings.periods = DR4_PERIODS;
    settings.circular_steps = Some(50_000);
    settings.motion = motion;
    start_flags(args, &mut settings)?;
    let threads = match value("--threads") {
        Some(v) => v.parse()?,
        None => std::thread::available_parallelism()?,
    };
    let selection = Selection::from_args(args)?;
    let offset = (REF_EPOCH - gaia_orbits::epoch::TIME_ZERO_YEAR) * gaia_orbits::epoch::DAYS_PER_YEAR;
    let mut reader = csv::Reader::from_path(&nss)?;
    let header = reader.headers()?.clone();
    let col = |name: &str| header.iter().position(|h| h == name);
    let need = |name: &str| col(name).ok_or_else(|| anyhow::anyhow!("no {name} column"));
    let (id, kind) = (need("source_id")?, need("solution_type")?);
    let fitted = ["period", "eccentricity", "semi_major_axis", "inclination", "parallax", "pmra", "pmdec", "jitter"];
    let mut head = String::from(
        "source_id,seed,null,points,baseline_days,significance,false_alarm_probability,flat,ln_l_truth,ln_l_keplerian,\
         bic_single,bic_acceleration,bic_jerk,bic_keplerian",
    );
    for n in fitted {
        head.push_str(&format!(",{n}_true,{n},{n}_error"));
    }
    head.push_str(",period2_true,period2,eccentricity2_true,eccentricity2");
    let (mut file, finished) = resumable(&out, &head, 2)?;
    let mut seen = HashSet::new();
    let mut done = 0;
    for record in reader.records() {
        let r = record?;
        if r[kind] != *kind_wanted || !seen.insert(r[id].to_owned()) {
            continue;
        }
        if done >= limit {
            break;
        }
        // The binary pipeline's solutions with fewer than 12 parameters
        // (circular or face-on fits; Arenou et al. 2026, Sect. 2.5.2) are
        // left out, as in the comparison (scripts/compare_headline.py).
        if matches!(&r[kind], "Orbital" | "OrbitalPoorlyConstrained") {
            let bits = col("bit_index").and_then(|i| r[i].parse::<u64>().ok()).ok_or_else(|| anyhow::anyhow!("no bit_index"))?;
            if bits.count_ones() < 13 {
                continue;
            }
        }
        let num = |name: &str| col(name).and_then(|i| r[i].parse::<f64>().ok()).filter(|v| v.is_finite());
        // An orbit from its Thiele-Innes constants, else its Campbell elements.
        let orbit_of = |suffix: &str| -> Option<orbit::TruthOrbit> {
            let get = |name: &str| num(&format!("{name}{suffix}"));
            let (period, periastron) = (get("period")?, get("t_periastron")? + offset);
            let eccentricity = get("eccentricity").unwrap_or(0.0);
            let ti: Option<Vec<f64>> = ["a", "b", "f", "g"].iter().map(|c| get(&format!("{c}_thiele_innes"))).collect();
            let thiele_innes = match ti {
                Some(t) => [t[0], t[1], t[2], t[3]],
                None => rustellar::orbit::AstrometricOrbit::from_campbell(
                    period,
                    eccentricity,
                    periastron,
                    get("semi_major_axis")?,
                    get("inclination")?.to_radians(),
                    get("arg_periastron").unwrap_or(0.0).to_radians(),
                    get("pos_ascending_node")?.to_radians(),
                )
                .ok()?
                .thiele_innes(),
            };
            Some(orbit::TruthOrbit { period, eccentricity, periastron, thiele_innes })
        };
        let Some(first) = orbit_of("") else { continue };
        let second = if count == 2 {
            let Some(o) = orbit_of("2") else { continue };
            Some(o)
        } else {
            None
        };
        let (Some(parallax), Some(pmra), Some(pmdec)) = (num("parallax"), num("pmra"), num("pmdec")) else { continue };
        let path = dir.join(format!("{}.csv", &r[id]));
        if !path.exists() {
            continue;
        }
        let ccds = epoch::read(&path)?;
        let Ok(Some(points)) = selection.points(&r[id], Some(&kind_wanted), &ccds) else { continue };
        let truth = orbit::Truth {
            period: first.period,
            eccentricity: first.eccentricity,
            periastron: first.periastron,
            thiele_innes: first.thiele_innes,
            parallax,
            proper_motion: (pmra, pmdec),
            acceleration: (num("acceleration_ra").unwrap_or(0.0), num("acceleration_dec").unwrap_or(0.0)),
            jerk: (num("derivative_acceleration_ra").unwrap_or(0.0), num("derivative_acceleration_dec").unwrap_or(0.0)),
            second,
            // With --dr4-errors the errors already hold the published jitter.
            jitter: if selection.dr4_errors { 0.0 } else { num("astrometric_jitter").unwrap_or(0.0) },
        };
        let truth = if null { truth.without_orbits() } else { truth };
        let Ok(campbell) = (if null { Ok([0.0; 4]) } else { truth.campbell() }) else { continue };
        done += 1;
        let significance = num("significance").unwrap_or(f64::NAN);
        let baseline = points.time.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - points.time.iter().copied().fold(f64::INFINITY, f64::min);
        // Each simulation's noise from its source and seed alone, so any
        // subset or order of sources (and a resumed run) draws the same;
        // the null simulations draw apart from the orbits'.
        let source: u64 = r[id].parse()?;
        let stream = if null { 0x5851_F42D_4C95_7F2D } else { 0 };
        for seed in 0..seeds {
            if finished.contains(&format!("{},{seed}", &r[id])) {
                continue;
            }
            let draw = source.wrapping_add(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ stream;
            let sim = orbit::simulate(&points, REF_EPOCH, &truth, draw);
            let solved = if count == 2 {
                orbit::solve_two(&sim, REF_EPOCH, &settings, threads)
            } else {
                orbit::solve(&sim, REF_EPOCH, &settings, threads)
            };
            let s = match solved {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("{} seed {seed}: {err}", &r[id]);
                    continue;
                }
            };
            let ln_truth = orbit::log_likelihood_at(&sim, REF_EPOCH, settings.jitter, motion, &truth.shapes()).unwrap_or(f64::NAN);
            let bic = s.bic(settings.jitter);
            write!(
                file,
                "{},{seed},{},{},{baseline},{significance},{},{},{ln_truth},{},{},{},{},{}",
                &r[id],
                u8::from(null),
                s.points,
                s.false_alarm_probability,
                s.flat,
                s.log_likelihood[3],
                bic[0],
                bic[1],
                bic[2],
                bic[3]
            )?;
            let pairs = [
                (truth.period, s.period),
                (truth.eccentricity, s.eccentricity),
                (campbell[0], s.semi_major_axis),
                (campbell[1], s.inclination),
                (truth.parallax, s.parallax),
                (truth.proper_motion.0, s.pmra),
                (truth.proper_motion.1, s.pmdec),
                (truth.jitter, s.jitter),
            ];
            for (t, fit) in pairs {
                write!(file, ",{t},{},{}", fit.value, fit.error)?;
            }
            let (p2t, e2t) = truth.second.map_or((f64::NAN, f64::NAN), |o| (o.period, o.eccentricity));
            let [p2, e2, ..] = s.second.unwrap_or([f64::NAN; 7]);
            writeln!(file, ",{p2t},{p2},{e2t},{e2}")?;
            file.flush()?;
        }
        eprintln!("{done}: {}", &r[id]);
    }
    Ok(())
}

fn orbit_command(args: &[String]) -> Result<()> {
    let (ids, dir, out) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]), PathBuf::from(&args[2]));
    let mut settings = Search::default();
    settings.grouped = !args.iter().any(|a| a == "--exact-scan");
    settings.jitter = !args.iter().any(|a| a == "--no-jitter");
    settings.local = args.iter().any(|a| a == "--local");
    // The DR4 exoplanet pipeline's data and search (Sahlmann et al. 2026,
    // Sects. 2.2.1, 3.3): its CCD selection, one measurement per transit,
    // periods of 1 to 50,000 d, 50,000 circular trials even in frequency.
    let selection = Selection::from_args(args)?;
    if selection.options.dr4 || selection.flags.is_some() {
        settings.periods = DR4_PERIODS;
        settings.circular_steps = Some(50_000);
    }
    // The model of --nss-type: the motion under the orbits, and one or two
    // orbits.
    let kind = args.iter().position(|a| a == "--nss-type").and_then(|i| args.get(i + 1));
    let (motion, count) = kind.map_or((Motion::Linear, 1), |k| model_of(k));
    settings.motion = motion;
    start_flags(args, &mut settings)?;
    if let Some(i) = args.iter().position(|a| a == "--max-period") {
        settings.periods.1 = args.get(i + 1).ok_or_else(|| anyhow::anyhow!(USAGE))?.parse()?;
    }
    let threads = match args.iter().position(|a| a == "--threads") {
        Some(i) => args.get(i + 1).ok_or_else(|| anyhow::anyhow!(USAGE))?.parse()?,
        None => std::thread::available_parallelism()?,
    };
    let mut reader = csv::Reader::from_path(&ids)?;
    let column = reader.headers()?.iter().position(|h| h == "source_id").ok_or_else(|| anyhow::anyhow!("no source_id column"))?;
    let sources: Vec<String> = reader.records().map(|r| r.map(|r| r[column].to_owned())).collect::<Result<_, _>>()?;
    let names = [
        "period", "eccentricity", "t_periastron", "semi_major_axis", "inclination",
        "arg_periastron", "pos_ascending_node", "parallax", "pmra", "pmdec",
    ];
    let mut header = String::from(
        "source_id,points,reduced_chi2,delta_chi2,periodogram_period,seconds,flat,visibility_periods,circular_period,false_alarm_probability,jitter_single,ln_l_single,ln_l_acceleration,ln_l_jerk,ln_l_keplerian,bic_single,bic_acceleration,bic_jerk,bic_keplerian",
    );
    for n in names.iter().chain(&["jitter"]) {
        header.push_str(&format!(",{n},{n}_error"));
    }
    // A two-orbit solution's second orbit, and ln L of the single orbit it
    // started from (empty columns otherwise).
    header.push_str(",keplerian_parameters,ln_l_one_orbit,period2,eccentricity2,t_periastron2,semi_major_axis2,inclination2,arg_periastron2,pos_ascending_node2");
    let (mut file, done) = resumable(&out, &header, 1)?;
    for source in sources {
        if done.contains(&source) {
            continue;
        }
        let path = dir.join(format!("{source}.csv"));
        if !path.exists() {
            eprintln!("{source}: no epoch file");
            continue;
        }
        let ccds = epoch::read(&path)?;
        let points = match selection.points(&source, None, &ccds) {
            Ok(Some(points)) => points,
            Ok(None) => {
                eprintln!("{source}: no flags for a DR4 orbit");
                continue;
            }
            Err(err) => {
                eprintln!("{source}: {err}");
                continue;
            }
        };
        let start = std::time::Instant::now();
        let solved = if count == 2 {
            orbit::solve_two(&points, REF_EPOCH, &settings, threads)
        } else {
            orbit::solve(&points, REF_EPOCH, &settings, threads)
        };
        let s = match solved {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{source}: {e}");
                continue;
            }
        };
        let seconds = start.elapsed().as_secs_f64();
        let values = [
            s.period, s.eccentricity, s.periastron, s.semi_major_axis, s.inclination,
            s.argument_of_periastron, s.ascending_node, s.parallax, s.pmra, s.pmdec,
        ];
        let bic = s.bic(settings.jitter);
        write!(
            file,
            "{source},{},{},{},{},{seconds},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            s.points,
            s.reduced_chi_squared(),
            s.chi_squared_background - s.chi_squared,
            s.periodogram_period,
            u8::from(s.flat),
            orbit::visibility_periods(&points.time),
            s.circular_period,
            s.false_alarm_probability,
            s.jitter_single,
            s.log_likelihood[0],
            s.log_likelihood[1],
            s.log_likelihood[2],
            s.log_likelihood[3],
            bic[0],
            bic[1],
            bic[2],
            bic[3]
        )?;
        for v in values.iter().chain([&s.jitter]) {
            write!(file, ",{},{}", v.value, v.error)?;
        }
        write!(file, ",{},{}", s.keplerian_parameters, s.log_likelihood_one_orbit)?;
        for v in s.second.unwrap_or([f64::NAN; 7]) {
            write!(file, ",{v}")?;
        }
        writeln!(file)?;
        file.flush()?;
        println!(
            "{source}: P {:.2} +- {:.2} d, e {:.4} +- {:.4}, a {:.3} +- {:.3} mas, i {:.2}, w {:.2}, W {:.2}, plx {:.4} +- {:.4}; jitter {:.3}; FAP {:.2e}; chi2/dof {:.2}; {seconds:.1} s",
            s.period.value, s.period.error, s.eccentricity.value, s.eccentricity.error,
            s.semi_major_axis.value, s.semi_major_axis.error, s.inclination.value,
            s.argument_of_periastron.value, s.ascending_node.value, s.parallax.value, s.parallax.error,
            s.jitter.value, s.false_alarm_probability, s.reduced_chi_squared()
        );
        println!(
            "  {} points, {} trials ({} per point-trial ns): periodogram {:.2} s, refine {:.2} s, curvature {:.3} s, Monte Carlo {:.2} s",
            s.points, s.trials,
            {
                #[allow(clippy::cast_precision_loss)]
                let v = s.timings[0] * 1e9 / (s.trials as f64 * s.points as f64);
                format!("{v:.2}")
            },
            s.timings[0], s.timings[1], s.timings[2], s.timings[3]
        );
    }
    Ok(())
}

fn speed_command(args: &[String]) -> Result<()> {
    let mut guard = 1e-8;
    let mut steps = (2, 1);
    let mut nodes = 4096;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--guard" => {
                guard = args[i + 1].parse()?;
                i += 2;
            }
            "--simd" => {
                steps = (args[i + 1].parse()?, args[i + 2].parse()?);
                i += 3;
            }
            "--table" => {
                nodes = args[i + 1].parse()?;
                i += 2;
            }
            f => {
                files.push(PathBuf::from(f));
                i += 1;
            }
        }
    }
    for f in files {
        gaia_orbits::speed::bench::source(&f, guard, steps, nodes)?;
    }
    Ok(())
}

/// Sources per hour two ways: one source at a time on every thread, or one
/// source per thread at once. `throughput EPOCH_CSV COPIES [THREADS]`.
fn throughput_command(args: &[String]) -> Result<()> {
    use std::num::NonZeroUsize;
    let path = PathBuf::from(&args[0]);
    let copies: usize = args[1].parse()?;
    let threads: usize = args.get(2).map_or(Ok(16), |t| t.parse())?;
    let ccds = epoch::read(&path)?;
    let first = ccds.first().ok_or_else(|| anyhow::anyhow!("no observations"))?;
    let points = epoch::points(&ccds, first.ra0, first.dec0, Options::default());
    let settings = Search::default();
    let all = NonZeroUsize::new(threads).ok_or_else(|| anyhow::anyhow!("threads"))?;
    let t = std::time::Instant::now();
    let mut a = Vec::new();
    for _ in 0..copies {
        a.push(orbit::solve(&points, 2017.5, &settings, all)?);
    }
    let within = t.elapsed().as_secs_f64();
    println!("one source at a time, {threads} threads each: {:.2} s per source; stages {:?}", within / copies as f64, a[0].timings);
    let t = std::time::Instant::now();
    let next = std::sync::Mutex::new(0usize);
    let b = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                {
                    let mut n = next.lock().expect("lock");
                    if *n >= copies {
                        break;
                    }
                    *n += 1;
                }
                let s = orbit::solve(&points, 2017.5, &settings, NonZeroUsize::MIN);
                b.lock().expect("lock").push(s);
            });
        }
    });
    let across = t.elapsed().as_secs_f64();
    let b: Vec<_> = b.into_inner().expect("lock").into_iter().collect::<Result<_>>()?;
    println!("{threads} sources at once, 1 thread each:   {:.2} s per source; stages {:?}", across / copies as f64, b[0].timings);
    let same = b.iter().all(|s| s.period == a[0].period && s.semi_major_axis == a[0].semi_major_axis && s.inclination == a[0].inclination);
    println!("results identical across modes and thread counts: {same}");
    Ok(())
}

/// The fast scan alone on `COPIES` copies of a source, `THREADS` at once.
fn scan_throughput(args: &[String]) -> Result<()> {
    use gaia_orbits::speed::{Grid, Problem, phases, table::Table};
    let path = PathBuf::from(&args[0]);
    let copies: usize = args[1].parse()?;
    let threads: usize = args.get(2).map_or(Ok(16), |t| t.parse())?;
    let ccds = epoch::read(&path)?;
    let first = ccds.first().ok_or_else(|| anyhow::anyhow!("no observations"))?;
    let points = epoch::points(&ccds, first.ra0, first.dec0, Options::default());
    let settings = Search::default();
    let search = orbit::periodogram(&points, 2017.5)?;
    let periods = search.periods(settings.periods.0, settings.periods.1, settings.oversampling)?;
    let grid = Grid::uniform(periods, settings.eccentricities.clone(), settings.phases);
    let tables: Vec<Table> = grid.eccentricities.iter().map(|&e| Table::new(e, 16_384)).collect();
    let t = std::time::Instant::now();
    let next = std::sync::Mutex::new(0usize);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                {
                    let mut n = next.lock().expect("lock");
                    if *n >= copies {
                        break;
                    }
                    *n += 1;
                }
                let prob = Problem::new(&points, 2017.5);
                std::hint::black_box(phases::scan(&prob, &grid, &tables));
            });
        }
    });
    let secs = t.elapsed().as_secs_f64();
    println!("{threads} threads: {:.4} s per source (setup and scan), {:.0} sources per hour", secs / copies as f64, 3600.0 * copies as f64 / secs);
    Ok(())
}

/// The crate's grouped scan against its exact one: seconds (best of 3, one
/// thread) and the largest relative difference in the per-period best fall.
fn crate_scan(args: &[String]) -> Result<()> {
    use std::num::NonZeroUsize;
    let settings = Search::default();
    for f in args {
        let path = PathBuf::from(f);
        let ccds = epoch::read(&path)?;
        let first = ccds.first().ok_or_else(|| anyhow::anyhow!("no observations"))?;
        let points = epoch::points(&ccds, first.ra0, first.dec0, Options::default());
        let search = orbit::periodogram(&points, 2017.5)?.with_eccentricities(settings.eccentricities.clone(), settings.phases)?;
        let periods = search.periods(settings.periods.0, settings.periods.1, settings.oversampling)?;
        let t = std::time::Instant::now();
        let exact = search.run(&periods, NonZeroUsize::MIN)?;
        let exact_secs = t.elapsed().as_secs_f64();
        let grouped = search.clone().with_groups(0.01)?;
        let mut best = f64::INFINITY;
        let mut res = None;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            res = Some(grouped.run(&periods, NonZeroUsize::MIN)?);
            best = best.min(t.elapsed().as_secs_f64());
        }
        let res = res.expect("ran");
        let worst = exact
            .delta_chi_squared()
            .iter()
            .zip(res.delta_chi_squared())
            .map(|(a, b)| (a - b).abs() / a.max(1.0))
            .fold(0.0, f64::max);
        let moved = (0..periods.len())
            .filter(|&i| exact.eccentricities()[i] != res.eccentricities()[i] || (exact.times_of_periastron()[i] - res.times_of_periastron()[i]).abs() > 1e-9)
            .count();
        println!(
            "{}: exact {exact_secs:.3} s, grouped {best:.3} s ({:.1}x); per-period best rel {worst:.2e}, moved {moved}, same best {}",
            path.file_stem().unwrap_or_default().to_string_lossy(),
            exact_secs / best,
            exact.best() == res.best()
        );
    }
    Ok(())
}
