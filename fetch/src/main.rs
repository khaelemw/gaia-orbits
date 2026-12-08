//! Gaia DR4 epoch astrometry from the bulk golden sample (G < 16), reading
//! only the pages that hold the requested sources.
//!
//! Usage: gaia-orbits-fetch IDS_CSV OUT_DIR [JOBS] [--spanning-only]
//!
//! With `--spanning-only`, only the sources whose rows span more than one
//! row group are fetched, replacing any file written before (an earlier
//! version read only the first row group).
//!
//! Run from the gaia-orbits folder (it reads and writes `data/golden`). The
//! files are sorted by source_id and carry a page index on every column, so
//! a source's rows are one run of rows, within one row group or continuing
//! into the next (and the next file): this reads the `source_id` column of
//! every row group whose range holds the source, then every column's pages
//! that overlap the run, and joins the parts in file and row-group order. Output is the same as `scripts/fetch_golden.py`, byte for byte:
//! OUT_DIR/<source_id>.csv with one row per CCD, all columns, and ids not in
//! the golden sample appended to OUT_DIR/missing.txt. Rerunning skips sources
//! done.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type};
use arrow_array::{Array, ArrayRef, RecordBatch};
use arrow_schema::DataType;
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryStreamExt};
use object_store::{ObjectStore, ObjectStoreExt};
use object_store::http::HttpBuilder;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, RowSelection, RowSelectionPolicy, RowSelector,
};
use parquet::arrow::async_reader::{AsyncFileReader, ParquetRecordBatchStreamBuilder};
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader};
use parquet::file::statistics::Statistics;
use tokio::sync::OnceCell;

const BASE: &str = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample";
const LISTING: &str = "data/golden/_data_file_sizes.txt";

/// Bytes fetched for metadata (footers, page indexes) and for pages.
static METADATA: AtomicU64 = AtomicU64::new(0);
static PAGES: AtomicU64 = AtomicU64::new(0);

/// One file over HTTP range requests, counting the bytes it fetches.
struct Reader {
    store: Arc<dyn ObjectStore>,
    path: object_store::path::Path,
    size: u64,
    counter: &'static AtomicU64,
}

impl AsyncFileReader for Reader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        self.counter.fetch_add(range.end - range.start, Ordering::Relaxed);
        async move {
            let r = range.clone();
            self.store.get_range(&self.path, range).await.map_err(|e| {
                parquet::errors::ParquetError::General(format!("{} bytes {r:?} of {}: {e}", self.path, self.size))
            })
        }
        .boxed()
    }

    fn get_byte_ranges(&mut self, ranges: Vec<Range<u64>>) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
        let n: u64 = ranges.iter().map(|r| r.end - r.start).sum();
        self.counter.fetch_add(n, Ordering::Relaxed);
        async move {
            self.store.get_ranges(&self.path, &ranges).await.map_err(|e| {
                parquet::errors::ParquetError::General(format!("{} ranges {ranges:?} of {}: {e}", self.path, self.size))
            })
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
        async move {
            let size = self.size;
            let metadata = ParquetMetaDataReader::new()
                .with_arrow_reader_options(options)
                .load_and_finish(self, size)
                .await?;
            Ok(Arc::new(metadata))
        }
        .boxed()
    }
}

type Located = (String, u64, usize);

/// The golden sample's files, by region, with their sizes.
struct Archive {
    store: Arc<dyn ObjectStore>,
    regions: HashMap<String, Vec<(String, u64)>>,
    metadata: Mutex<HashMap<String, Arc<OnceCell<ArrowReaderMetadata>>>>,
}

impl Archive {
    async fn open() -> Result<Self> {
        let store: Arc<dyn ObjectStore> = Arc::new(HttpBuilder::new().with_url(BASE).build()?);
        if !Path::new(LISTING).exists() {
            let bytes = store
                .get(&object_store::path::Path::from("_data_file_sizes.txt"))
                .await?
                .bytes()
                .await?;
            std::fs::create_dir_all("data/golden")?;
            std::fs::write(format!("{LISTING}.tmp"), &bytes)?;
            std::fs::rename(format!("{LISTING}.tmp"), LISTING)?;
        }
        let mut regions: HashMap<String, Vec<(String, u64)>> = HashMap::new();
        for line in std::fs::read_to_string(LISTING)?.lines() {
            let Some(rest) = line.strip_prefix("./data/") else { continue };
            let mut parts = rest.split_whitespace();
            let (Some(path), Some(size)) = (parts.next(), parts.next()) else { continue };
            let region = path
                .split('/')
                .next()
                .and_then(|r| r.split('=').nth(1))
                .ok_or_else(|| anyhow!("bad listing line {line}"))?;
            regions.entry(region.to_owned()).or_default().push((format!("data/{path}"), size.parse()?));
        }
        Ok(Self { store, regions, metadata: Mutex::new(HashMap::new()) })
    }

    fn reader(&self, file: &str, size: u64, counter: &'static AtomicU64) -> Reader {
        let path = object_store::path::Path::from_url_path(file).expect("listing paths are valid");
        Reader { store: self.store.clone(), path, size, counter }
    }

    /// A file's metadata with its page index, read once.
    async fn metadata(&self, file: &str, size: u64) -> Result<ArrowReaderMetadata> {
        let cell = self.metadata.lock().expect("not poisoned").entry(file.to_owned()).or_default().clone();
        let m = cell
            .get_or_try_init(|| async {
                let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Required);
                ArrowReaderMetadata::load_async(&mut self.reader(file, size, &METADATA), options).await
            })
            .await?;
        Ok(m.clone())
    }

    /// The region a source falls in (its level-12 HEALPix pixel's path), as
    /// `fetch_golden.py` finds it: the longest listed prefix.
    fn region_of(&self, source: i64) -> Option<&str> {
        let pix = source >> 35;
        let mut path = String::new();
        path.push(char::from(b"0123456789AB"[usize::try_from(pix >> 24).ok()?]));
        for k in (0..12).rev() {
            path.push(char::from(b'0' + u8::try_from((pix >> (2 * k)) & 3).ok()?));
        }
        self.regions.keys().filter(|r| path.starts_with(r.as_str())).max_by_key(|r| r.len()).map(String::as_str)
    }

    /// Every file, size and row group whose source_id range holds `source`,
    /// in file and row-group order.
    async fn locate(&self, source: i64) -> Result<Vec<Located>> {
        let Some(region) = self.region_of(source) else { return Ok(Vec::new()) };
        let mut found = Vec::new();
        let mut files = self.regions[region].clone();
        files.sort();
        for (file, size) in &files {
            let m = self.metadata(file, *size).await?;
            let md = m.metadata();
            let col = source_id_column(md)?;
            for (g, rg) in md.row_groups().iter().enumerate() {
                if let Some(Statistics::Int64(s)) = rg.column(col).statistics()
                    && let (Some(lo), Some(hi)) = (s.min_opt(), s.max_opt())
                    && (*lo..=*hi).contains(&source)
                {
                    found.push((file.clone(), *size, g));
                }
            }
        }
        Ok(found)
    }

    /// The rows of `wanted` in row group `g` of `file`, all columns, read
    /// page by page.
    async fn read(&self, file: &str, size: u64, g: usize, wanted: &HashSet<i64>) -> Result<Vec<RecordBatch>> {
        let m = self.metadata(file, size).await?;
        let col = source_id_column(m.metadata())?;
        let ids: Vec<RecordBatch> = ParquetRecordBatchStreamBuilder::new_with_metadata(self.reader(file, size, &PAGES), m.clone())
            .with_row_groups(vec![g])
            .with_projection(ProjectionMask::leaves(m.metadata().file_metadata().schema_descr(), [col]))
            .with_batch_size(1 << 20)
            .build()?
            .try_collect()
            .await?;
        // Runs of wanted rows, as alternating skips and selects.
        let mut selectors = Vec::new();
        let (mut run, mut selecting) = (0usize, false);
        let flush = |run: usize, selecting: bool, selectors: &mut Vec<RowSelector>| {
            if run > 0 {
                selectors.push(if selecting { RowSelector::select(run) } else { RowSelector::skip(run) });
            }
        };
        for b in &ids {
            for v in b.column(0).as_primitive::<Int64Type>().iter() {
                let hit = v.is_some_and(|v| wanted.contains(&v));
                if hit != selecting {
                    flush(run, selecting, &mut selectors);
                    run = 0;
                    selecting = hit;
                }
                run += 1;
            }
        }
        flush(run, selecting, &mut selectors);
        if selectors.iter().all(|s| s.skip) {
            return Ok(Vec::new());
        }
        Ok(ParquetRecordBatchStreamBuilder::new_with_metadata(self.reader(file, size, &PAGES), m.clone())
            .with_row_groups(vec![g])
            .with_row_selection(RowSelection::from(selectors))
            .with_row_selection_policy(RowSelectionPolicy::Selectors)
            .with_batch_size(1 << 16)
            .build()?
            .try_collect()
            .await?)
    }
}

fn source_id_column(md: &ParquetMetaData) -> Result<usize> {
    md.file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|c| c.path().string() == "source_id")
        .ok_or_else(|| anyhow!("no source_id column"))
}

/// The shortest significant digits that read back as `x > 0`, and the
/// decimal exponent of the first, as Python finds them: where two strings of
/// that length are equally close to `x` (an exact tie), the even last digit.
/// Rust's shortest formatting rounds such ties up.
fn shortest_digits(x: f64) -> (String, i32) {
    let split = |s: &str| -> (String, i32) {
        let (m, e) = s.split_once('e').expect("{:e} has an exponent");
        (m.chars().filter(|c| *c != '.').collect(), e.parse().expect("integer exponent"))
    };
    let (digits, exp) = split(&format!("{x:e}"));
    let n = digits.len();
    // A tie needs the exact value to end in a 5 one place past the digits.
    let (more, more_exp) = split(&format!("{:.*e}", n + 24, x));
    if more_exp != exp || more.as_bytes()[n] != b'5' || more[n + 1..].bytes().any(|b| b != b'0') {
        return (digits, exp);
    }
    // Every f64 has an exact decimal expansion of at most 767 digits.
    let (exact, _) = split(&format!("{:.800e}", x));
    if exact[n + 1..].bytes().any(|b| b != b'0') {
        return (digits, exp);
    }
    let mut down: Vec<u8> = exact.as_bytes()[..n].to_vec();
    if (down[n - 1] - b'0').is_multiple_of(2) {
        return (String::from_utf8(down).expect("ascii"), exp);
    }
    // Round up; the carry cannot run past the first digit, or a shorter
    // string would have read back.
    let mut i = n - 1;
    loop {
        if down[i] == b'9' {
            down[i] = b'0';
            i -= 1;
        } else {
            down[i] += 1;
            break;
        }
    }
    (String::from_utf8(down).expect("ascii"), exp)
}

/// `repr(x)` as Python writes a float: the shortest digits that round-trip,
/// fixed notation for decimal exponents from -4 to 15, else `d.ddde+XX`.
fn python_float(x: f64, out: &mut String) {
    if x.is_nan() {
        return;
    }
    if x.is_infinite() {
        out.push_str(if x > 0.0 { "inf" } else { "-inf" });
        return;
    }
    if x == 0.0 {
        out.push_str(if x.is_sign_negative() { "-0.0" } else { "0.0" });
        return;
    }
    let negative = x.is_sign_negative();
    let (digits, exp) = shortest_digits(x.abs());
    let n = i32::try_from(digits.len()).expect("few digits");
    let decpt = exp + 1;
    if negative {
        out.push('-');
    }
    if -4 < decpt && decpt <= 16 {
        if decpt <= 0 {
            out.push_str("0.");
            for _ in 0..-decpt {
                out.push('0');
            }
            out.push_str(&digits);
        } else if decpt >= n {
            out.push_str(&digits);
            for _ in 0..decpt - n {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            let (a, b) = digits.split_at(usize::try_from(decpt).expect("positive"));
            out.push_str(a);
            out.push('.');
            out.push_str(b);
        }
    } else {
        out.push_str(&digits[..1]);
        if n > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(out, "e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
}

/// One cell, as `fetch_golden.py`'s `cell`: empty for null or NaN.
fn cell(a: &dyn Array, i: usize, out: &mut String) -> Result<()> {
    if a.is_null(i) {
        return Ok(());
    }
    match a.data_type() {
        DataType::Int64 => {
            let _ = write!(out, "{}", a.as_primitive::<Int64Type>().value(i));
        }
        DataType::Int32 => {
            let _ = write!(out, "{}", a.as_primitive::<Int32Type>().value(i));
        }
        DataType::Float64 => python_float(a.as_primitive::<Float64Type>().value(i), out),
        DataType::Float32 => python_float(f64::from(a.as_primitive::<Float32Type>().value(i)), out),
        DataType::Boolean => out.push(if a.as_boolean().value(i) { '1' } else { '0' }),
        t => bail!("unexpected column type {t}"),
    }
    Ok(())
}

/// The CSV text for one source: one row per CCD, scalars then `ccd` then the
/// lists, as `fetch_golden.py`'s `flatten`.
fn flatten(batches: &[RecordBatch], source: i64, sid: usize) -> Result<String> {
    let schema = batches[0].schema();
    let is_list = |i: usize| matches!(schema.field(i).data_type(), DataType::List(_));
    let scalars: Vec<usize> = (0..schema.fields().len()).filter(|&i| !is_list(i)).collect();
    let lists: Vec<usize> = (0..schema.fields().len()).filter(|&i| is_list(i)).collect();
    let mut out = String::new();
    let names: Vec<&str> = scalars
        .iter()
        .map(|&i| schema.field(i).name().as_str())
        .chain(["ccd"])
        .chain(lists.iter().map(|&i| schema.field(i).name().as_str()))
        .collect();
    out.push_str(&names.join(","));
    out.push_str("\r\n");
    for b in batches {
        let ids = b.column(sid).as_primitive::<Int64Type>();
        let list_arrays: Vec<_> = lists.iter().map(|&i| b.column(i).as_list::<i32>()).collect();
        for r in 0..b.num_rows() {
            if ids.is_null(r) || ids.value(r) != source {
                continue;
            }
            let values: Vec<Option<ArrayRef>> =
                list_arrays.iter().map(|l| (!l.is_null(r)).then(|| l.value(r))).collect();
            let width = values.iter().flatten().map(|v| v.len()).max().unwrap_or(1);
            for k in 0..width {
                for &i in &scalars {
                    cell(b.column(i).as_ref(), r, &mut out)?;
                    out.push(',');
                }
                let _ = write!(out, "{k}");
                for v in &values {
                    out.push(',');
                    if let Some(v) = v
                        && k < v.len()
                    {
                        cell(v.as_ref(), k, &mut out)?;
                    }
                }
                out.push_str("\r\n");
            }
        }
    }
    Ok(out)
}

fn read_ids(path: &Path) -> Result<Vec<i64>> {
    let mut reader = csv::Reader::from_path(path).with_context(|| format!("reading {}", path.display()))?;
    let col = reader
        .headers()?
        .iter()
        .position(|h| h == "source_id")
        .ok_or_else(|| anyhow!("{} has no source_id column", path.display()))?;
    let mut ids = Vec::new();
    for r in reader.records() {
        ids.push(r?[col].parse()?);
    }
    Ok(ids)
}

/// Writes every wanted source found in one row group; returns those absent.
/// One source whose rows span several row groups: each part read, joined in
/// order. Whether it had any rows.
async fn fetch_spanning(archive: &Archive, source: i64, parts: &[Located], out_dir: &Path) -> Result<bool> {
    let wanted = HashSet::from([source]);
    let mut batches = Vec::new();
    for (file, size, g) in parts {
        batches.extend(archive.read(file, *size, *g, &wanted).await?);
    }
    let Some(first) = batches.first() else { return Ok(false) };
    let sid = first.schema().index_of("source_id")?;
    let text = flatten(&batches, source, sid)?;
    let tmp = out_dir.join(format!("{source}.csv.tmp"));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, out_dir.join(format!("{source}.csv")))?;
    Ok(true)
}

async fn fetch_group(archive: &Archive, key: &Located, wanted: &HashSet<i64>, out_dir: &Path) -> Result<Vec<i64>> {
    let (file, size, g) = key;
    let batches = archive.read(file, *size, *g, wanted).await?;
    let mut present = HashSet::new();
    if let Some(first) = batches.first() {
        let sid = first.schema().index_of("source_id")?;
        for b in &batches {
            present.extend(b.column(sid).as_primitive::<Int64Type>().iter().flatten());
        }
        for &s in &present {
            let text = flatten(&batches, s, sid)?;
            let tmp = out_dir.join(format!("{s}.csv.tmp"));
            std::fs::write(&tmp, text)?;
            std::fs::rename(&tmp, out_dir.join(format!("{s}.csv")))?;
        }
    }
    Ok(wanted.iter().copied().filter(|w| !present.contains(w)).collect())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        bail!("usage: gaia-orbits-fetch IDS_CSV OUT_DIR [JOBS]");
    }
    let out_dir = PathBuf::from(&args[2]);
    let spanning_only = args.iter().any(|a| a == "--spanning-only");
    let jobs: usize = args.get(3).filter(|a| !a.starts_with("--")).map_or(Ok(16), |j| j.parse())?;
    std::fs::create_dir_all(&out_dir)?;
    let missing_path = out_dir.join("missing.txt");
    let missing: HashSet<i64> = if missing_path.exists() {
        std::fs::read_to_string(&missing_path)?.lines().filter_map(|l| l.trim().parse().ok()).collect()
    } else {
        HashSet::new()
    };
    let ids = read_ids(Path::new(&args[1]))?;
    let mut seen = HashSet::new();
    let todo: Vec<i64> = ids
        .iter()
        .copied()
        .filter(|i| seen.insert(*i) && !missing.contains(i) && (spanning_only || !out_dir.join(format!("{i}.csv")).exists()))
        .collect();
    println!("{} sources, {} to fetch", seen.len(), todo.len());
    let archive = Archive::open().await?;
    let start = Instant::now();

    let located: Vec<(i64, Vec<Located>)> = futures::stream::iter(todo.iter().copied())
        .map(|s| {
            let archive = &archive;
            async move { Ok::<_, anyhow::Error>((s, archive.locate(s).await?)) }
        })
        .buffer_unordered(jobs)
        .try_collect()
        .await?;
    let mut groups: BTreeMap<Located, HashSet<i64>> = BTreeMap::new();
    let mut spanning: Vec<(i64, Vec<Located>)> = Vec::new();
    let mut absent = Vec::new();
    for (s, hits) in located {
        match hits.len() {
            0 => absent.push(s),
            1 if !spanning_only => {
                groups.entry(hits[0].clone()).or_default().insert(s);
            }
            1 => {}
            _ => spanning.push((s, hits)),
        }
    }
    spanning.sort();
    for (s, parts) in &spanning {
        if !fetch_spanning(&archive, *s, parts, &out_dir).await? {
            absent.push(*s);
        }
    }
    println!("{} sources span more than one row group: {:?}", spanning.len(), spanning.iter().map(|(s, p)| (*s, p.len())).collect::<Vec<_>>());
    println!(
        "located in {:.1} s: {} row groups, {:.1} MB of metadata",
        start.elapsed().as_secs_f64(),
        groups.len(),
        METADATA.load(Ordering::Relaxed) as f64 / 1e6
    );

    let total = groups.len();
    let done = AtomicUsize::new(0);
    let gone: Vec<Vec<i64>> = futures::stream::iter(groups.iter())
        .map(|(key, wanted)| {
            let (archive, out_dir, done) = (&archive, &out_dir, &done);
            async move {
                let gone = fetch_group(archive, key, wanted, out_dir).await?;
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                if n % 100 == 0 || n == total {
                    println!(
                        "{n}/{total} row groups, {:.0} s, {:.0} MB of pages",
                        start.elapsed().as_secs_f64(),
                        PAGES.load(Ordering::Relaxed) as f64 / 1e6
                    );
                }
                Ok::<_, anyhow::Error>(gone)
            }
        })
        .buffer_unordered(jobs)
        .try_collect()
        .await?;
    absent.extend(gone.into_iter().flatten());
    if !absent.is_empty() {
        use std::io::Write;
        let mut fh = std::fs::OpenOptions::new().create(true).append(true).open(&missing_path)?;
        for i in &absent {
            writeln!(fh, "{i}")?;
        }
        println!("{} not in the golden sample", absent.len());
    }
    let secs = start.elapsed().as_secs_f64();
    let mb = (PAGES.load(Ordering::Relaxed) + METADATA.load(Ordering::Relaxed)) as f64 / 1e6;
    let n = todo.len().max(1) as f64;
    println!(
        "{} sources in {secs:.1} s ({:.2} s a source); {mb:.0} MB fetched in all ({:.1} MB a source, {:.1} MB/s)",
        todo.len(),
        secs / n,
        mb / n,
        mb / secs
    );
    Ok(())
}
