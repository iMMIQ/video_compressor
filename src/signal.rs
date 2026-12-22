use anyhow::{Context, Result};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Output, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_signal(_sig: libc::c_int) {
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

/// Install SIGINT and SIGTERM handlers for graceful shutdown.
pub fn install_signal_handlers() {
    #[cfg(unix)]
    unsafe {
        libc::signal(
            libc::SIGINT,
            handle_signal as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGTERM,
            handle_signal as *const () as libc::sighandler_t,
        );
    }
}

/// Check whether a shutdown signal has been received.
#[inline]
pub fn is_shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(Ordering::SeqCst)
}

/// Real-time output file size watchdog: kills the encoder immediately if
/// the growing temporary output reaches or exceeds `max_bytes`.
#[derive(Debug, Clone, Copy)]
pub struct SizeWatchdog<'a> {
    pub watch_path: &'a Path,
    pub max_bytes: u64,
}

/// Real-time progress snapshot emitted during a full video encode.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LiveEncodeStats {
    /// Encoded media timestamp in seconds (available from FFmpeg `-progress pipe:1`).
    pub out_time_secs: Option<f64>,
    /// Encoding speed multiplier relative to realtime (e.g. `4.8` for `4.8x`).
    pub speed: Option<f64>,
    /// Current bytes written to the output file.
    pub written_bytes: u64,
}

pub type ProgressCallback = Arc<dyn Fn(LiveEncodeStats) + Send + Sync>;

/// Outcome of a watched external command or two-stage pipeline.
#[derive(Debug)]
pub enum WatchedOutcome {
    Finished(Output),
    SizeLimitExceeded { written_bytes: u64 },
}

enum WaitOutcome {
    Exited(Vec<ExitStatus>),
    SizeLimitExceeded(u64),
}

fn spawn_pipe_reader<R: Read + Send + 'static>(pipe: Option<R>) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = pipe {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    })
}

/// Parse an FFmpeg `HH:MM:SS.xxxxxx` timestamp string into seconds.
fn parse_ffmpeg_hms(s: &str) -> Option<f64> {
    let mut parts = s.trim().split(':');
    let h: f64 = parts.next()?.parse().ok()?;
    let m: f64 = parts.next()?.parse().ok()?;
    let sec: f64 = parts.next()?.parse().ok()?;
    let total = h * 3600.0 + m * 60.0 + sec;
    (total.is_finite() && total >= 0.0).then_some(total)
}

/// Update `stats` from one `key=value` line of FFmpeg `-progress pipe:1`.
/// Returns `true` when a progress frame (`progress=continue` or `progress=end`) completes.
pub fn apply_ffmpeg_progress_line(line: &str, stats: &mut LiveEncodeStats) -> bool {
    let Some((key, raw_val)) = line.trim().split_once('=') else {
        return false;
    };
    let val = raw_val.trim();
    match key.trim() {
        "out_time_us" => {
            if let Ok(us) = val.parse::<i64>()
                && us >= 0
            {
                stats.out_time_secs = Some(us as f64 / 1_000_000.0);
            }
        }
        "out_time" => {
            if stats.out_time_secs.is_none()
                && let Some(secs) = parse_ffmpeg_hms(val)
            {
                stats.out_time_secs = Some(secs);
            }
        }
        "total_size" => {
            if let Ok(bytes) = val.parse::<u64>() {
                stats.written_bytes = bytes;
            }
        }
        "speed" => {
            let cleaned = val.trim_end_matches('x').trim();
            if let Ok(sp) = cleaned.parse::<f64>()
                && sp.is_finite()
                && sp > 0.0
            {
                stats.speed = Some(sp);
            }
        }
        "progress" => return true,
        _ => {}
    }
    false
}

fn spawn_ffmpeg_progress_reader<R: Read + Send + 'static>(
    pipe: Option<R>,
    cb: ProgressCallback,
) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let Some(p) = pipe else {
            return Vec::new();
        };
        let mut reader = BufReader::new(p);
        let mut line = String::new();
        let mut stats = LiveEncodeStats::default();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if apply_ffmpeg_progress_line(&line, &mut stats) {
                        cb(stats);
                    }
                }
            }
        }
        Vec::new()
    })
}

fn kill_and_reap_all(children: &mut [&mut Child]) {
    for child in children.iter_mut() {
        let _ = child.kill();
    }
    for child in children.iter_mut() {
        let _ = child.wait();
    }
}

// ============================================================================
// Incremental Matroska (EBML) timestamp tracker for live GStreamer progress
// ============================================================================

/// Read an EBML variable-length integer (VINT).
/// Returns `(value, byte_len, is_unknown_size)`.
fn read_ebml_vint(buf: &[u8], keep_marker: bool) -> Option<(u64, usize, bool)> {
    let first = *buf.first()?;
    if first == 0 {
        return None;
    }
    let len = (first.leading_zeros() as usize) + 1;
    if len > 8 || buf.len() < len {
        return None;
    }
    let mask = 0x80u8 >> (len - 1);
    let mut val = if keep_marker {
        first as u64
    } else {
        (first & (mask - 1)) as u64
    };
    for &b in &buf[1..len] {
        val = (val << 8) | (b as u64);
    }
    let unknown = !keep_marker && val == ((1u64 << (7 * len)) - 1);
    Some((val, len, unknown))
}

fn read_be_uint(buf: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in buf {
        v = (v << 8) | (b as u64);
    }
    v
}

/// Incremental sequential EBML parser that follows a growing `.mkv` file from byte 0
/// with O(new frames) cost per poll (seeking past compressed frame payloads) to extract
/// live media timestamp and smoothed encoding speed for GStreamer `matroskamux`.
struct MkvProgressTracker {
    pos: u64,
    timestamp_scale_ns: u64,
    current_cluster_ts: i64,
    latest_time_secs: Option<f64>,
    latest_speed: Option<f64>,
    started_at: Instant,
    window: VecDeque<(Instant, f64)>,
}

impl MkvProgressTracker {
    const MAX_ELEMENTS_PER_POLL: usize = 8192;
    const SPEED_WINDOW_SECS: f64 = 10.0;

    fn new() -> Self {
        Self {
            pos: 0,
            timestamp_scale_ns: 1_000_000,
            current_cluster_ts: 0,
            latest_time_secs: None,
            latest_speed: None,
            started_at: Instant::now(),
            window: VecDeque::with_capacity(16),
        }
    }

    fn poll(&mut self, path: &Path, file_len: u64) {
        if file_len <= self.pos {
            return;
        }
        let Ok(mut file) = File::open(path) else {
            return;
        };

        let mut hdr = [0u8; 24];
        let mut small = [0u8; 12];
        let mut steps = 0usize;

        while self.pos < file_len && steps < Self::MAX_ELEMENTS_PER_POLL {
            steps += 1;
            if file.seek(SeekFrom::Start(self.pos)).is_err() {
                break;
            }
            let avail = (file_len - self.pos).min(hdr.len() as u64) as usize;
            if avail < 2 || file.read_exact(&mut hdr[..avail]).is_err() {
                break;
            }
            let Some((eid, id_len, _)) = read_ebml_vint(&hdr[..avail], true) else {
                break;
            };
            let Some((sz, sz_len, unknown)) = read_ebml_vint(&hdr[id_len..avail], false) else {
                break;
            };
            let Some(data_pos) = self.pos.checked_add((id_len + sz_len) as u64) else {
                break;
            };

            // Descend into container elements: Segment, Info, Cluster, BlockGroup.
            if matches!(eid, 0x1853_8067 | 0x1549_A966 | 0x1F43_B675 | 0xA0) {
                self.pos = data_pos;
                continue;
            }

            if unknown {
                break;
            }
            let Some(next_pos) = data_pos.checked_add(sz) else {
                break;
            };
            // Wait if the current element is still partially written at EOF.
            if next_pos > file_len {
                break;
            }

            match eid {
                // TimestampScale (Segment -> Info)
                0x2A_D7B1 if (1..=8).contains(&sz) => {
                    let n = sz as usize;
                    if file.seek(SeekFrom::Start(data_pos)).is_ok()
                        && file.read_exact(&mut small[..n]).is_ok()
                    {
                        let scale = read_be_uint(&small[..n]);
                        if scale > 0 {
                            self.timestamp_scale_ns = scale;
                        }
                    }
                }
                // Cluster Timestamp
                0xE7 if (1..=8).contains(&sz) => {
                    let n = sz as usize;
                    if file.seek(SeekFrom::Start(data_pos)).is_ok()
                        && file.read_exact(&mut small[..n]).is_ok()
                    {
                        self.current_cluster_ts = read_be_uint(&small[..n]) as i64;
                    }
                }
                // SimpleBlock (0xA3) or Block (0xA1): Track VINT + signed 16-bit relative timestamp
                0xA3 | 0xA1 if sz >= 4 => {
                    let n = (sz as usize).min(small.len());
                    if file.seek(SeekFrom::Start(data_pos)).is_ok()
                        && file.read_exact(&mut small[..n]).is_ok()
                        && let Some((_, track_len, _)) = read_ebml_vint(&small[..n], false)
                        && track_len + 2 <= n
                    {
                        let rel = i16::from_be_bytes([small[track_len], small[track_len + 1]]) as i64;
                        let ticks = self.current_cluster_ts.saturating_add(rel);
                        if ticks >= 0 {
                            let secs = (ticks as f64) * (self.timestamp_scale_ns as f64) / 1e9;
                            if secs.is_finite()
                                && self.latest_time_secs.is_none_or(|prev| secs >= prev)
                            {
                                self.latest_time_secs = Some(secs);
                            }
                        }
                    }
                }
                _ => {}
            }

            self.pos = next_pos;
        }

        if let Some(secs) = self.latest_time_secs {
            let now = Instant::now();
            self.window.push_back((now, secs));
            while self.window.len() > 2
                && let Some(&(oldest_t, _)) = self.window.front()
                && now.duration_since(oldest_t).as_secs_f64() > Self::SPEED_WINDOW_SECS
            {
                self.window.pop_front();
            }

            if let Some(&(oldest_t, oldest_secs)) = self.window.front() {
                let dt = now.duration_since(oldest_t).as_secs_f64();
                let ds = secs - oldest_secs;
                if dt >= 1.5 && ds > 0.0 {
                    self.latest_speed = Some(ds / dt);
                } else {
                    let total_dt = now.duration_since(self.started_at).as_secs_f64();
                    if total_dt >= 1.5 && secs > 0.0 {
                        self.latest_speed = Some(secs / total_dt);
                    }
                }
            }
        }
    }
}

/// Shared polling loop for 1-stage commands and 2-stage pipelines with SIGINT
/// cancellation, optional real-time output size watchdog, and optional file-size progress polling.
fn wait_children_watched(
    children: &mut [&mut Child],
    watchdog: Option<SizeWatchdog<'_>>,
    size_watch_path: Option<&Path>,
    size_progress_cb: Option<&ProgressCallback>,
    context_msg: &str,
) -> Result<WaitOutcome> {
    let mut statuses: Vec<Option<ExitStatus>> = vec![None; children.len()];
    let mut tick: u32 = 0;
    let track_mkv_ts = size_progress_cb.is_some()
        && watchdog
            .map(|w| w.watch_path)
            .or(size_watch_path)
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("mkv"));
    let mut mkv_tracker = track_mkv_ts.then(MkvProgressTracker::new);

    loop {
        for (i, child) in children.iter_mut().enumerate() {
            if statuses[i].is_none() {
                statuses[i] = child.try_wait().with_context(|| context_msg.to_string())?;
            }
        }

        // In a 2-stage pipeline, if the downstream consumer exits early with failure,
        // terminate the upstream producer so it does not hang writing to a broken pipe.
        if children.len() == 2
            && let Some(cons_st) = statuses[1]
            && !cons_st.success()
            && statuses[0].is_none()
        {
            let _ = children[0].kill();
        }

        if statuses.iter().all(Option::is_some) {
            return Ok(WaitOutcome::Exited(
                statuses.into_iter().map(Option::unwrap).collect(),
            ));
        }

        if is_shutdown_requested() {
            kill_and_reap_all(children);
            anyhow::bail!("收到中断信号，已终止子进程");
        }

        if tick.is_multiple_of(5) {
            let probe_path = watchdog.map(|w| w.watch_path).or(size_watch_path);
            if let Some(p) = probe_path
                && let Ok(meta) = std::fs::metadata(p)
            {
                let written_bytes = meta.len();
                if let Some(wd) = watchdog
                    && written_bytes >= wd.max_bytes
                {
                    kill_and_reap_all(children);
                    return Ok(WaitOutcome::SizeLimitExceeded(written_bytes));
                }
                if let Some(tracker) = mkv_tracker.as_mut()
                    && tick.is_multiple_of(20)
                {
                    tracker.poll(p, written_bytes);
                }
                if let Some(cb) = size_progress_cb {
                    cb(LiveEncodeStats {
                        out_time_secs: mkv_tracker.as_ref().and_then(|t| t.latest_time_secs),
                        speed: mkv_tracker.as_ref().and_then(|t| t.latest_speed),
                        written_bytes,
                    });
                }
            }
        }

        tick = tick.wrapping_add(1);
        thread::sleep(Duration::from_millis(50));
    }
}

/// Run an external command while monitoring the global shutdown flag.
pub fn run_command_cancellable(cmd: &mut Command, context_msg: &str) -> Result<Output> {
    match run_command_watched_progress(cmd, None, None, None, false, context_msg)? {
        WatchedOutcome::Finished(out) => Ok(out),
        WatchedOutcome::SizeLimitExceeded { .. } => unreachable!(),
    }
}

/// Run an external command with optional real-time output size watchdog and live progress reporting.
/// When `parse_ffmpeg_progress` is true, `stdout` is parsed as FFmpeg `-progress pipe:1`.
/// Otherwise, if `progress_cb` and `size_watch_path` (or `watchdog`) are provided, output file size
/// is polled every 250ms.
pub fn run_command_watched_progress(
    cmd: &mut Command,
    watchdog: Option<SizeWatchdog<'_>>,
    size_watch_path: Option<&Path>,
    progress_cb: Option<ProgressCallback>,
    parse_ffmpeg_progress: bool,
    context_msg: &str,
) -> Result<WatchedOutcome> {
    if is_shutdown_requested() {
        anyhow::bail!("收到中断信号，取消执行");
    }

    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().with_context(|| context_msg.to_string())?;
    let stdout_handle = if parse_ffmpeg_progress
        && let Some(cb) = progress_cb.clone()
    {
        spawn_ffmpeg_progress_reader(child.stdout.take(), cb)
    } else {
        spawn_pipe_reader(child.stdout.take())
    };
    let stderr_handle = spawn_pipe_reader(child.stderr.take());

    let poll_cb = (!parse_ffmpeg_progress).then_some(progress_cb).flatten();
    let wait_res = wait_children_watched(
        &mut [&mut child],
        watchdog,
        size_watch_path,
        poll_cb.as_ref(),
        context_msg,
    );
    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();

    match wait_res? {
        WaitOutcome::SizeLimitExceeded(written_bytes) => {
            Ok(WatchedOutcome::SizeLimitExceeded { written_bytes })
        }
        WaitOutcome::Exited(statuses) => Ok(WatchedOutcome::Finished(Output {
            status: statuses[0],
            stdout,
            stderr,
        })),
    }
}

/// Run a two-stage OS pipe (`producer | consumer`) directly without a shell,
/// safely handling filenames with spaces/quotes/unicode, SIGINT cancellation,
/// optional real-time output size watchdog, and optional output-size progress polling.
pub fn run_pipeline_watched_progress(
    producer: &mut Command,
    consumer: &mut Command,
    watchdog: Option<SizeWatchdog<'_>>,
    size_watch_path: Option<&Path>,
    progress_cb: Option<ProgressCallback>,
    context_msg: &str,
) -> Result<WatchedOutcome> {
    if is_shutdown_requested() {
        anyhow::bail!("收到中断信号，取消执行");
    }

    producer
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut prod_child = producer
        .spawn()
        .with_context(|| format!("{} (启动上游解码进程失败)", context_msg))?;

    let prod_stdout = prod_child
        .stdout
        .take()
        .context("无法接管上游进程标准输出管道")?;

    consumer
        .stdin(Stdio::from(prod_stdout))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut cons_child = match consumer.spawn() {
        Ok(c) => c,
        Err(e) => {
            kill_and_reap_all(&mut [&mut prod_child]);
            return Err(
                anyhow::Error::new(e).context(format!("{} (启动下游编码进程失败)", context_msg))
            );
        }
    };

    let prod_err_handle = spawn_pipe_reader(prod_child.stderr.take());
    let cons_out_handle = spawn_pipe_reader(cons_child.stdout.take());
    let cons_err_handle = spawn_pipe_reader(cons_child.stderr.take());

    let wait_res = wait_children_watched(
        &mut [&mut prod_child, &mut cons_child],
        watchdog,
        size_watch_path,
        progress_cb.as_ref(),
        context_msg,
    );
    let prod_err = prod_err_handle.join().unwrap_or_default();
    let cons_out = cons_out_handle.join().unwrap_or_default();
    let mut combined_err = cons_err_handle.join().unwrap_or_default();

    match wait_res? {
        WaitOutcome::SizeLimitExceeded(written_bytes) => {
            Ok(WatchedOutcome::SizeLimitExceeded { written_bytes })
        }
        WaitOutcome::Exited(statuses) => {
            if !prod_err.is_empty() {
                if !combined_err.is_empty() {
                    combined_err.push(b'\n');
                }
                combined_err.extend_from_slice(&prod_err);
            }
            let status = if !statuses[1].success() {
                statuses[1]
            } else {
                statuses[0]
            };
            Ok(WatchedOutcome::Finished(Output {
                status,
                stdout: cons_out,
                stderr: combined_err,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_ffmpeg_progress_block_extracts_time_speed_and_size() {
        let block = "\
frame=480
fps=144.2
total_size=52428800
out_time_us=16000000
speed= 4.82x
progress=continue
";
        let mut stats = LiveEncodeStats::default();
        let mut fired = false;
        for line in block.lines() {
            if apply_ffmpeg_progress_line(line, &mut stats) {
                fired = true;
            }
        }
        assert!(fired);
        assert_eq!(stats.written_bytes, 52_428_800);
        assert!((stats.out_time_secs.unwrap() - 16.0).abs() < 1e-6);
        assert!((stats.speed.unwrap() - 4.82).abs() < 1e-6);
    }

    fn ebml_vint_size(val: usize) -> Vec<u8> {
        if val < 0x7F {
            vec![0x80 | (val as u8)]
        } else {
            vec![0x40 | ((val >> 8) as u8), (val & 0xFF) as u8]
        }
    }

    fn ebml_elem(id: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(id.len() + 2 + payload.len());
        out.extend_from_slice(id);
        out.extend_from_slice(&ebml_vint_size(payload.len()));
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn mkv_progress_tracker_parses_incremental_clusters_and_partial_writes() {
        use std::io::Write;

        let mut tmp = tempfile::NamedTempFile::with_suffix(".mkv").unwrap();
        let mut tracker = MkvProgressTracker::new();

        // Build minimal Matroska header: EBML + unknown-size Segment + Info (TimestampScale=1ms)
        let mut header = Vec::new();
        header.extend_from_slice(&ebml_elem(&[0x1A, 0x45, 0xDF, 0xA3], &[0x42, 0x86, 0x81, 0x01]));
        header.extend_from_slice(&[0x18, 0x53, 0x80, 0x67, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
        let ts_scale = ebml_elem(&[0x2A, 0xD7, 0xB1], &1_000_000u32.to_be_bytes());
        header.extend_from_slice(&ebml_elem(&[0x15, 0x49, 0xA9, 0x66], &ts_scale));

        // Cluster 1 at 10.000s (10000 ms) with SimpleBlock rel_ts=+250ms (10.250s)
        let mut block1 = vec![0x81, 0x00, 0xFA, 0x80]; // track=1, rel=250, flags=keyframe
        block1.extend_from_slice(&[0xAA; 16]);
        let sb1 = ebml_elem(&[0xA3], &block1);

        let mut c1 = Vec::new();
        c1.extend_from_slice(&[0x1F, 0x43, 0xB6, 0x75, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
        c1.extend_from_slice(&ebml_elem(&[0xE7], &10_000u16.to_be_bytes()));
        // Write only first half of SimpleBlock 1 to test partial-write resilience
        tmp.write_all(&header).unwrap();
        tmp.write_all(&c1).unwrap();
        tmp.write_all(&sb1[..10]).unwrap();
        tmp.flush().unwrap();

        let len1 = std::fs::metadata(tmp.path()).unwrap().len();
        tracker.poll(tmp.path(), len1);
        assert!(tracker.latest_time_secs.is_none());

        // Complete SimpleBlock 1 and append BlockGroup (0xA0 -> Block 0xA1) at rel_ts=+500ms (10.500s)
        let mut block2 = vec![0x81, 0x01, 0xF4, 0x00]; // track=1, rel=500
        block2.extend_from_slice(&[0xBB; 12]);
        let bg = ebml_elem(&[0xA0], &ebml_elem(&[0xA1], &block2));
        tmp.write_all(&sb1[10..]).unwrap();
        tmp.write_all(&bg).unwrap();
        tmp.flush().unwrap();

        let len2 = std::fs::metadata(tmp.path()).unwrap().len();
        tracker.poll(tmp.path(), len2);
        assert!((tracker.latest_time_secs.unwrap() - 10.5).abs() < 1e-6);
        assert_eq!(tracker.pos, len2);
    }
}
