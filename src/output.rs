//! Output files a stopped run resumes, and the DR4 solution types' models.

use std::collections::HashSet;
use std::io::Write;
use std::path::Path;

use anyhow::{Result, bail};
use rustellar::orbit::Motion;

/// An output CSV to add rows to. If `out` exists with this `header`, its
/// complete rows are kept (a partial last line, from a run stopped while
/// writing, is cut off) and the first `key_columns` fields of each are
/// returned, so a rerun skips what is done and resumes where a stopped run
/// ended; the rows come out as an uninterrupted run writes them. A new file
/// gets the header.
///
/// # Errors
///
/// For an existing file with another header, or from the file system.
pub fn resumable(out: &Path, header: &str, key_columns: usize) -> Result<(std::io::BufWriter<std::fs::File>, HashSet<String>)> {
    let mut done = HashSet::new();
    if out.exists() {
        let text = std::fs::read_to_string(out)?;
        let complete = text.rfind('\n').map_or(0, |i| i + 1);
        let mut lines = text[..complete].lines();
        match lines.next() {
            Some(h) if h == header => {
                for line in lines {
                    done.insert(line.split(',').take(key_columns).collect::<Vec<_>>().join(","));
                }
                let file = std::fs::OpenOptions::new().write(true).open(out)?;
                file.set_len(complete as u64)?;
                let file = std::fs::OpenOptions::new().append(true).open(out)?;
                eprintln!("{}: resuming after {} rows", out.display(), done.len());
                return Ok((std::io::BufWriter::new(file), done));
            }
            None => {}
            Some(_) => bail!("{} exists with another header; remove it to start again", out.display()),
        }
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(file, "{header}")?;
    file.flush()?;
    Ok((file, done))
}

/// The motion under the orbits of a DR4 exoplanet-pipeline solution type
/// (Sahlmann et al. 2026, Table 1), and how many orbits it has.
#[must_use]
pub fn model_of(kind: &str) -> (Motion, usize) {
    match kind {
        "OrbitalAlternativeAcceleration" => (Motion::Accelerated, 1),
        "OrbitalAlternativeJerk" => (Motion::Jerk, 1),
        "OrbitalAlternativeMultiple" => (Motion::Linear, 2),
        _ => (Motion::Linear, 1),
    }
}
