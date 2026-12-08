use std::io::Write;

use crate::output::resumable;

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("gaia-orbits-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// A new file gets the header; rerun, the complete rows are kept and their
/// keys returned, a partial last line is cut off, and rows added after
/// them give the file an uninterrupted run writes.
#[test]
fn resumes_after_the_last_complete_row() {
    let path = scratch("resume.csv");
    let _ = std::fs::remove_file(&path);
    let (mut f, done) = resumable(&path, "id,seed,x", 2).unwrap();
    assert!(done.is_empty());
    writeln!(f, "1,0,0.5").unwrap();
    writeln!(f, "1,1,0.25").unwrap();
    write!(f, "2,0,0.1").unwrap(); // stopped mid-row
    drop(f);
    let (mut f, done) = resumable(&path, "id,seed,x", 2).unwrap();
    assert_eq!(done.len(), 2);
    assert!(done.contains("1,0") && done.contains("1,1") && !done.contains("2,0"));
    writeln!(f, "2,0,0.125").unwrap();
    drop(f);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "id,seed,x\n1,0,0.5\n1,1,0.25\n2,0,0.125\n");
    // Another header: refused, the file untouched.
    assert!(resumable(&path, "id,x", 1).is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 4);
    // An empty file (stopped before the header) starts again.
    std::fs::write(&path, "").unwrap();
    let (f, done) = resumable(&path, "id,x", 1).unwrap();
    drop(f);
    assert!(done.is_empty());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "id,x\n");
    std::fs::remove_file(&path).unwrap();
}
