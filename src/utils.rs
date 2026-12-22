use crate::model::ProcessResult;
use crate::signal::is_shutdown_requested;
use crate::state::StateCache;
use anyhow::{Context, Result};
use filetime::{FileTime, set_file_times};
use std::fs::{File, Metadata};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tempfile::NamedTempFile;

static CUSTOM_TEMP_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Configure an explicit directory for local temporary / NFS staging files (`--temp-dir`).
pub fn configure_temp_dir(dir: PathBuf) -> Result<()> {
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("无法创建临时目录: {}", dir.display()))?;
    let _ = CUSTOM_TEMP_DIR.set(dir);
    Ok(())
}

/// Active directory for local temporary files (`--temp-dir` if set, otherwise `std::env::temp_dir()` / `$TMPDIR`).
pub fn staging_temp_dir() -> PathBuf {
    CUSTOM_TEMP_DIR
        .get()
        .cloned()
        .unwrap_or_else(std::env::temp_dir)
}

/// Create a temporary file with the given suffix inside `staging_temp_dir()`.
pub fn create_temp_file(suffix: &str) -> Result<NamedTempFile> {
    let dir = staging_temp_dir();
    NamedTempFile::with_suffix_in(suffix, &dir)
        .with_context(|| format!("无法在临时目录 {} 创建临时文件", dir.display()))
}

/// Format bytes to human readable string.
pub fn format_size(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    const GB: u64 = MB * 1024;
    const TB: u64 = GB * 1024;

    if bytes >= TB {
        format!("{:.2} TB", bytes as f64 / TB as f64)
    } else if bytes >= GB {
        format!("{:.2} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.2} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.2} KB", bytes as f64 / KB as f64)
    } else {
        format!("{} B", bytes)
    }
}

/// Format seconds into a compact human-readable duration (e.g. `12.4s`, `4m08s`, `1h05m12s`).
pub fn format_duration(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "0.0s".to_string();
    }
    if secs < 60.0 {
        return format!("{:.1}s", secs);
    }
    let total = secs.round() as u64;
    let hours = total / 3600;
    let mins = (total % 3600) / 60;
    let rem = total % 60;
    if hours > 0 {
        format!("{}h{:02}m{:02}s", hours, mins, rem)
    } else {
        format!("{}m{:02}s", mins, rem)
    }
}

/// Render `path` relative to `root` when possible, avoiding long repetitive prefixes.
pub fn display_rel_path(path: &Path, root: &Path) -> String {
    if path == root {
        return path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
    }
    if let Ok(rel) = path.strip_prefix(root)
        && !rel.as_os_str().is_empty()
    {
        return rel.display().to_string();
    }
    path.display().to_string()
}

/// Approximate terminal display width (columns) of a Unicode scalar value.
/// Handles common CJK / fullwidth characters so live TTY lines never accidentally wrap.
#[inline]
pub fn char_display_width(ch: char) -> usize {
    let cp = ch as u32;
    if ch.is_control() || (0x0300..=0x036F).contains(&cp) {
        return 0;
    }
    if cp < 0x1100 {
        return 1;
    }
    let is_wide = matches!(
        cp,
        0x1100..=0x115F
            | 0x2329..=0x232A
            | 0x2E80..=0x303E
            | 0x3040..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE6F
            | 0xFF01..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x1F300..=0x1FAFF
            | 0x20000..=0x2FFFD
            | 0x30000..=0x3FFFD
    );
    if is_wide { 2 } else { 1 }
}

/// Display column width of a string (ignoring ANSI SGR escape sequences).
pub fn str_display_width(s: &str) -> usize {
    let mut width = 0usize;
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.as_str().starts_with('[') {
            let _ = chars.next(); // consume '[' before scanning CSI final byte
            for esc in chars.by_ref() {
                if ('@'..='~').contains(&esc) {
                    break;
                }
            }
            continue;
        }
        width += char_display_width(ch);
    }
    width
}

/// Truncate plain text on the right with `…` to fit within `max_cols` terminal columns.
pub fn truncate_tail_cols(s: &str, max_cols: usize) -> String {
    if str_display_width(s) <= max_cols {
        return s.to_string();
    }
    if max_cols == 0 {
        return String::new();
    }
    if max_cols == 1 {
        return "…".to_string();
    }
    let budget = max_cols - 1;
    let mut out = String::new();
    let mut used = 0usize;
    for ch in s.chars() {
        let w = char_display_width(ch);
        if used + w > budget {
            break;
        }
        out.push(ch);
        used += w;
    }
    out.push('…');
    out
}

/// Truncate a path/string in the middle with `…` so both directory prefix and filename stay visible.
pub fn truncate_middle_cols(s: &str, max_cols: usize) -> String {
    if str_display_width(s) <= max_cols {
        return s.to_string();
    }
    if max_cols <= 3 {
        return truncate_tail_cols(s, max_cols);
    }
    let budget = max_cols - 1;
    let left_budget = budget / 3;
    let right_budget = budget - left_budget;

    let mut left = String::new();
    let mut left_used = 0usize;
    for ch in s.chars() {
        let w = char_display_width(ch);
        if left_used + w > left_budget {
            break;
        }
        left.push(ch);
        left_used += w;
    }

    let mut right_rev = Vec::new();
    let mut right_used = 0usize;
    for ch in s.chars().rev() {
        let w = char_display_width(ch);
        if right_used + w > right_budget {
            break;
        }
        right_rev.push(ch);
        right_used += w;
    }
    right_rev.reverse();
    let right: String = right_rev.into_iter().collect();

    format!("{}…{}", left, right)
}

/// Truncate a string that may contain ANSI SGR escape codes to at most `max_cols` visible columns,
/// appending a reset sequence if truncated inside an active ANSI style.
pub fn truncate_ansi_cols(s: &str, max_cols: usize) -> String {
    if str_display_width(s) <= max_cols {
        return s.to_string();
    }
    if max_cols == 0 {
        return String::new();
    }
    let budget = max_cols.saturating_sub(1);
    let mut out = String::with_capacity(s.len());
    let mut used = 0usize;
    let mut saw_ansi = false;
    let mut chars = s.chars();

    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.as_str().starts_with('[') {
            saw_ansi = true;
            out.push(ch);
            if let Some(bracket) = chars.next() {
                out.push(bracket);
            }
            for esc in chars.by_ref() {
                out.push(esc);
                if ('@'..='~').contains(&esc) {
                    break;
                }
            }
            continue;
        }
        let w = char_display_width(ch);
        if used + w > budget {
            if max_cols >= 1 {
                out.push('…');
            }
            if saw_ansi {
                out.push_str("\x1b[0m");
            }
            return out;
        }
        out.push(ch);
        used += w;
    }
    out
}

/// Detect current terminal column width (defaults to 100 when unavailable).
pub fn terminal_width() -> usize {
    #[cfg(unix)]
    {
        let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
        if unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) } == 0
            && ws.ws_col > 0
        {
            return (ws.ws_col as usize).clamp(40, 300);
        }
    }
    std::env::var("COLUMNS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|c| c.clamp(40, 300))
        .unwrap_or(100)
}

/// Generate video output path: same directory as input, with `.mp4` extension.
pub fn get_output_path(input_path: &Path) -> PathBuf {
    input_path.with_extension("mp4")
}

/// Generate image output path: same directory as input, with `.webp` extension.
pub fn get_image_output_path(input_path: &Path) -> PathBuf {
    input_path.with_extension("webp")
}

/// Extract modification time in Unix seconds for state caching.
pub fn file_mtime_secs(metadata: &Metadata) -> i64 {
    FileTime::from_last_modification_time(metadata).unix_seconds()
}

/// Validated metadata gathered during media pre-flight checks.
pub struct PreflightInfo {
    pub metadata: Metadata,
    pub input_size: u64,
    pub mtime_secs: i64,
}

impl PreflightInfo {
    pub fn record_skip(
        &self,
        input_path: &Path,
        state_cache: Option<&StateCache>,
        reason: String,
        permanent: bool,
    ) -> Result<ProcessResult> {
        if let Some(cache) = state_cache {
            if permanent {
                cache.record_permanent_skip(input_path, self.input_size, self.mtime_secs, &reason);
            } else {
                cache.record_skip(input_path, self.input_size, self.mtime_secs, &reason);
            }
        }
        Ok(ProcessResult::Skipped(reason))
    }
}

/// Shared pre-flight check for video & image processing:
/// 1. Abort early on shutdown signal.
/// 2. Guard against clobbering a pre-existing distinct output file.
/// 3. Read file metadata once and check optional persistent skip cache.
pub fn preflight_media_file(
    input_path: &Path,
    output_path: &Path,
    state_cache: Option<&StateCache>,
    ignore_cache: bool,
) -> Result<std::result::Result<PreflightInfo, ProcessResult>> {
    if is_shutdown_requested() {
        anyhow::bail!("收到中断信号，跳过处理");
    }
    if output_path.exists() && output_path != input_path {
        return Ok(Err(ProcessResult::Skipped(format!(
            "目标已存在，跳过避免覆盖: {}",
            output_path.display()
        ))));
    }

    let metadata = std::fs::metadata(input_path).context("无法读取输入文件元数据")?;
    let input_size = metadata.len();
    let mtime_secs = file_mtime_secs(&metadata);

    if !ignore_cache
        && let Some(cache) = state_cache
        && let Some(reason) = cache.get_cached_skip(input_path, input_size, mtime_secs)
    {
        return Ok(Err(ProcessResult::Skipped(format!("{} (缓存)", reason))));
    }

    Ok(Ok(PreflightInfo {
        metadata,
        input_size,
        mtime_secs,
    }))
}

/// Create a temporary file in the same directory as `target_path` so that
/// persisting it to `target_path` is an atomic same-filesystem rename.
pub fn create_temp_in_same_dir(target_path: &Path, suffix: &str) -> Result<NamedTempFile> {
    let parent = target_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    NamedTempFile::with_suffix_in(suffix, parent)
        .with_context(|| format!("无法在 {} 创建临时文件", parent.display()))
}

#[cfg(unix)]
fn existing_probe_cpath(path: &Path) -> Option<std::ffi::CString> {
    use std::os::unix::ffi::OsStrExt;

    let probe_path = if path.exists() {
        path
    } else {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
    };
    std::ffi::CString::new(probe_path.as_os_str().as_bytes()).ok()
}

/// Detect whether `path` resides on a network/remote filesystem (NFS, SMB/CIFS, FUSE, Ceph, Lustre).
/// Used to stage `+faststart` MP4 rewrites on fast local `/tmp` and stream-copy once over the network.
#[cfg(target_os = "linux")]
pub fn is_network_filesystem(path: &Path) -> bool {
    let Some(cpath) = existing_probe_cpath(path) else {
        return false;
    };
    let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statfs(cpath.as_ptr(), &mut stat) } != 0 {
        return false;
    }

    const NFS_SUPER_MAGIC: i64 = 0x6969;
    const SMB_SUPER_MAGIC: i64 = 0x517B;
    const CIFS_SUPER_MAGIC: i64 = 0xFF53_4D42;
    const SMB2_SUPER_MAGIC: i64 = 0xFE53_4D42;
    const FUSE_SUPER_MAGIC: i64 = 0x6573_5546;
    const CEPH_SUPER_MAGIC: i64 = 0x00C3_6400;
    const LUSTRE_SUPER_MAGIC: i64 = 0x0BD0_0BD0;

    matches!(
        stat.f_type as i64,
        NFS_SUPER_MAGIC
            | SMB_SUPER_MAGIC
            | CIFS_SUPER_MAGIC
            | SMB2_SUPER_MAGIC
            | FUSE_SUPER_MAGIC
            | CEPH_SUPER_MAGIC
            | LUSTRE_SUPER_MAGIC
    )
}

#[cfg(not(target_os = "linux"))]
pub fn is_network_filesystem(_path: &Path) -> bool {
    false
}

/// Query free bytes available to unprivileged users on the filesystem containing `path`.
#[cfg(unix)]
pub fn available_space_bytes(path: &Path) -> Option<u64> {
    let cpath = existing_probe_cpath(path)?;
    let mut vfs: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(cpath.as_ptr(), &mut vfs) } != 0 {
        return None;
    }
    Some((vfs.f_bavail as u64).saturating_mul(vfs.f_frsize as u64))
}

#[cfg(not(unix))]
pub fn available_space_bytes(_path: &Path) -> Option<u64> {
    None
}

/// Stream-copy a local staged file into a destination `NamedTempFile` using a 1 MiB buffer
/// (maximizes sequential NFS write throughput while keeping memory bounded).
pub fn copy_file_to_temp(src_path: &Path, dst_temp: &mut NamedTempFile) -> Result<u64> {
    const BUF_SIZE: usize = 1024 * 1024;
    let mut reader = File::open(src_path)
        .with_context(|| format!("无法打开暂存文件: {}", src_path.display()))?;
    let writer = dst_temp.as_file_mut();
    let mut buf = vec![0u8; BUF_SIZE];
    let mut total: u64 = 0;

    loop {
        let n = reader.read(&mut buf).context("读取本地暂存文件失败")?;
        if n == 0 {
            break;
        }
        writer
            .write_all(&buf[..n])
            .context("写入目标目录临时文件失败")?;
        total += n as u64;
    }
    writer.flush().context("刷新目标目录临时文件失败")?;
    Ok(total)
}

/// Crash-safe file replacement:
/// 1. Refuses to clobber a pre-existing distinct target file.
/// 2. Atomically persists `temp_file` (created in the same directory) to `output_path`.
/// 3. Only AFTER `output_path` is durable, deletes `input_path` (when its name differs).
/// 4. Restores original atime, mtime, and permissions.
pub fn atomic_replace_from_temp(
    temp_file: NamedTempFile,
    input_path: &Path,
    output_path: &Path,
    original_metadata: &Metadata,
) -> Result<()> {
    if output_path.exists() && output_path != input_path {
        anyhow::bail!("目标已存在，拒绝覆盖: {}", output_path.display());
    }

    let original_atime = FileTime::from_last_access_time(original_metadata);
    let original_mtime = FileTime::from_last_modification_time(original_metadata);
    let original_permissions = original_metadata.permissions();

    temp_file.persist(output_path).map_err(|e| {
        anyhow::anyhow!(
            "无法原子替换输出文件 {}: {}",
            output_path.display(),
            e.error
        )
    })?;

    if output_path != input_path {
        std::fs::remove_file(input_path)
            .with_context(|| format!("新文件已就位，但删除原文件失败: {}", input_path.display()))?;
    }

    set_file_times(output_path, original_atime, original_mtime).context("无法设置文件时间戳")?;
    std::fs::set_permissions(output_path, original_permissions).context("无法设置文件权限")?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn format_size_units() {
        assert_eq!(format_size(512), "512 B");
        assert_eq!(format_size(2048), "2.00 KB");
        assert_eq!(format_size(3 * 1024 * 1024), "3.00 MB");
        assert_eq!(format_size(2 * 1024 * 1024 * 1024), "2.00 GB");
        assert_eq!(format_size(3 * 1024 * 1024 * 1024 * 1024), "3.00 TB");
    }

    #[test]
    fn format_duration_ranges() {
        assert_eq!(format_duration(0.0), "0.0s");
        assert_eq!(format_duration(12.34), "12.3s");
        assert_eq!(format_duration(65.0), "1m05s");
        assert_eq!(format_duration(3725.0), "1h02m05s");
    }

    #[test]
    fn display_rel_path_strips_root_prefix() {
        let root = Path::new("/mnt/nas/media");
        assert_eq!(
            display_rel_path(Path::new("/mnt/nas/media/2025/a.mp4"), root),
            "2025/a.mp4"
        );
        assert_eq!(
            display_rel_path(Path::new("/mnt/nas/media/a.mp4"), Path::new("/mnt/nas/media/a.mp4")),
            "a.mp4"
        );
    }

    #[test]
    fn cjk_and_ansi_width_truncation_never_exceeds_limit() {
        let s = "2025/旅行视频/非常长的文件名称_4K_HDR.mov";
        let mid = truncate_middle_cols(s, 24);
        assert!(str_display_width(&mid) <= 24);
        assert!(mid.contains('…'));

        let styled = "\x1b[32m✓ 视频压缩完成 非常长的一行内容测试\x1b[0m";
        let cut = truncate_ansi_cols(styled, 16);
        assert!(str_display_width(&cut) <= 16);
        assert!(cut.ends_with("\x1b[0m"));
    }

    #[test]
    fn output_paths_replace_extension() {
        assert_eq!(
            get_output_path(Path::new("/a/b/movie.avi")),
            PathBuf::from("/a/b/movie.mp4")
        );
        assert_eq!(
            get_image_output_path(Path::new("/a/b/photo.JPEG")),
            PathBuf::from("/a/b/photo.webp")
        );
    }

    #[test]
    fn atomic_replace_preserves_times_and_removes_distinct_source() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("clip.avi");
        let dst = dir.path().join("clip.mp4");
        std::fs::write(&src, b"original-avi-bytes").unwrap();

        let atime = FileTime::from_unix_time(1_700_000_001, 0);
        let mtime = FileTime::from_unix_time(1_700_000_002, 0);
        set_file_times(&src, atime, mtime).unwrap();
        let meta = std::fs::metadata(&src).unwrap();

        let mut tmp = create_temp_in_same_dir(&dst, ".mp4").unwrap();
        tmp.write_all(b"new-mp4").unwrap();
        tmp.flush().unwrap();

        atomic_replace_from_temp(tmp, &src, &dst, &meta).unwrap();

        assert!(!src.exists());
        let after = std::fs::metadata(&dst).unwrap();
        assert_eq!(FileTime::from_last_access_time(&after), atime);
        assert_eq!(FileTime::from_last_modification_time(&after), mtime);
        assert_eq!(std::fs::read(&dst).unwrap(), b"new-mp4");
    }

    #[test]
    fn atomic_replace_refuses_to_clobber_existing_target() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("clip.avi");
        let dst = dir.path().join("clip.mp4");
        std::fs::write(&src, b"avi").unwrap();
        std::fs::write(&dst, b"existing-mp4").unwrap();
        let meta = std::fs::metadata(&src).unwrap();

        let mut tmp = create_temp_in_same_dir(&dst, ".mp4").unwrap();
        tmp.write_all(b"new-mp4").unwrap();

        let err = atomic_replace_from_temp(tmp, &src, &dst, &meta).unwrap_err();
        assert!(err.to_string().contains("拒绝覆盖"));
        assert_eq!(std::fs::read(&src).unwrap(), b"avi");
        assert_eq!(std::fs::read(&dst).unwrap(), b"existing-mp4");
    }

    #[test]
    fn local_tmp_space_and_buffered_copy() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!is_network_filesystem(dir.path()));
        assert!(available_space_bytes(dir.path()).unwrap_or(0) > 0);

        let src = dir.path().join("staged.mp4");
        let payload = vec![0xABu8; 2 * 1024 * 1024 + 123];
        std::fs::write(&src, &payload).unwrap();

        let mut dst = create_temp_in_same_dir(&dir.path().join("final.mp4"), ".mp4").unwrap();
        let copied = copy_file_to_temp(&src, &mut dst).unwrap();
        assert_eq!(copied, payload.len() as u64);
        assert_eq!(std::fs::read(dst.path()).unwrap(), payload);
    }
}
