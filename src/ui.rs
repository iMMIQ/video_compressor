use crate::logging::{LogLevel, current_level};
use crate::model::{ConversionStats, FileStats, MediaStats};
use crate::signal::is_shutdown_requested;
use crate::utils::{
    display_rel_path, format_duration, format_size, terminal_width, truncate_ansi_cols,
    truncate_middle_cols,
};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const MAX_VISIBLE_WORKERS: usize = 6;
const MAX_FAILURE_RECAP: usize = 20;

/// Minimal ANSI SGR styling helper (zero external dependencies).
#[derive(Debug, Clone, Copy)]
pub struct Style {
    pub enabled: bool,
}

impl Style {
    pub fn new(enabled: bool) -> Self {
        Self { enabled }
    }

    fn wrap(&self, code: &str, text: &str) -> String {
        if self.enabled {
            format!("\x1b[{}m{}\x1b[0m", code, text)
        } else {
            text.to_string()
        }
    }

    pub fn bold(&self, text: &str) -> String {
        self.wrap("1", text)
    }

    pub fn dim(&self, text: &str) -> String {
        self.wrap("2", text)
    }

    pub fn green(&self, text: &str) -> String {
        self.wrap("32", text)
    }

    pub fn bold_green(&self, text: &str) -> String {
        self.wrap("1;32", text)
    }

    pub fn yellow(&self, text: &str) -> String {
        self.wrap("33", text)
    }

    pub fn bold_yellow(&self, text: &str) -> String {
        self.wrap("1;33", text)
    }

    pub fn red(&self, text: &str) -> String {
        self.wrap("31", text)
    }

    pub fn bold_red(&self, text: &str) -> String {
        self.wrap("1;31", text)
    }

    pub fn cyan(&self, text: &str) -> String {
        self.wrap("36", text)
    }

    pub fn bold_cyan(&self, text: &str) -> String {
        self.wrap("1;36", text)
    }
}

/// Fine-grained processing stage for an active video worker.
#[derive(Debug, Clone)]
pub enum VideoStage {
    Probing,
    Sampling,
    Searching {
        step: u8,
        total: u8,
        q: u8,
    },
    WaitingSlot,
    Encoding {
        percent: Option<f64>,
        speed: Option<f64>,
        written_bytes: u64,
        predicted_bytes: Option<u64>,
        eta_secs: Option<f64>,
    },
    Remuxing,
    Verifying,
    StagingCopy,
}

impl VideoStage {
    fn format_short(&self, hw_in_use: usize, hw_limit: usize) -> String {
        match self {
            Self::Probing => "探测媒体信息...".to_string(),
            Self::Sampling => "提取 6s 感知样本...".to_string(),
            Self::Searching { step, total, q } => {
                format!("感知搜索 {}/{} · Q={}", step, total, q)
            }
            Self::WaitingSlot => format!("等待硬件槽 ({}/{})", hw_in_use, hw_limit.max(1)),
            Self::Encoding {
                percent,
                speed,
                written_bytes,
                predicted_bytes,
                eta_secs,
            } => {
                let mut parts = Vec::with_capacity(4);
                if let Some(p) = percent {
                    parts.push(format!("编码中 {:>4.1}%", p.clamp(0.0, 99.9)));
                } else {
                    parts.push("编码中".to_string());
                }
                if let Some(sp) = speed
                    && *sp > 0.0
                {
                    if *sp < 1.0 {
                        parts.push(format!("{:.2}x", sp));
                    } else {
                        parts.push(format!("{:.1}x", sp));
                    }
                }
                if *written_bytes > 0 {
                    if let Some(pred) = predicted_bytes
                        && *pred > 0
                        && percent.is_none()
                    {
                        parts.push(format!(
                            "{}/~{}",
                            format_size(*written_bytes),
                            format_size(*pred)
                        ));
                    } else {
                        parts.push(format_size(*written_bytes));
                    }
                }
                if let Some(eta) = eta_secs
                    && *eta >= 1.0
                {
                    parts.push(format!("剩 ~{}", format_duration(*eta)));
                }
                parts.join(" · ")
            }
            Self::Remuxing => "封装 MP4 (+faststart)...".to_string(),
            Self::Verifying => "校验输出完整性...".to_string(),
            Self::StagingCopy => "回写网络存储...".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
struct WorkerEntry {
    rel_path: String,
    stage: VideoStage,
    started_at: Instant,
}

/// Shared terminal coordinator so normal log lines, stderr errors, and live TTY footer
/// never interleave or corrupt cursor positioning.
struct TermCoordinator {
    active_ui: Option<Arc<Ui>>,
    rendered_lines: usize,
}

static TERM: OnceLock<Mutex<TermCoordinator>> = OnceLock::new();

fn term_lock() -> &'static Mutex<TermCoordinator> {
    TERM.get_or_init(|| {
        Mutex::new(TermCoordinator {
            active_ui: None,
            rendered_lines: 0,
        })
    })
}

fn clear_footer_locked(out: &mut impl Write, rendered_lines: &mut usize) {
    if *rendered_lines == 0 {
        return;
    }
    let _ = write!(out, "\r");
    if *rendered_lines > 1 {
        let _ = write!(out, "\x1b[{}A", *rendered_lines - 1);
    }
    let _ = write!(out, "\x1b[J");
    *rendered_lines = 0;
}

fn draw_footer_locked(out: &mut impl Write, ui: &Ui, rendered_lines: &mut usize) {
    let lines = ui.render_dashboard_lines(terminal_width());
    if lines.is_empty() {
        return;
    }
    // Synchronized output wrapper (DEC mode 2026): prevents flicker on modern terminals,
    // safely ignored on older terminals.
    let _ = write!(out, "\x1b[?2026h");
    for (idx, line) in lines.iter().enumerate() {
        if idx > 0 {
            let _ = writeln!(out);
        }
        let _ = write!(out, "{}", line);
    }
    let _ = write!(out, "\x1b[?2026l");
    *rendered_lines = lines.len();
}

/// Write a line to stdout safely above any active live dashboard footer.
pub fn write_stdout_line(msg: &str) {
    let mut coord = term_lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut out = io::stdout().lock();
    clear_footer_locked(&mut out, &mut coord.rendered_lines);
    let _ = writeln!(out, "{}", msg);
    if let Some(ui) = coord.active_ui.clone()
        && ui.live_active.load(Ordering::Relaxed)
    {
        draw_footer_locked(&mut out, &ui, &mut coord.rendered_lines);
    }
    let _ = out.flush();
}

/// Write a line to stderr safely without corrupting the stdout dashboard footer.
pub fn write_stderr_line(msg: &str) {
    let mut coord = term_lock().lock().unwrap_or_else(|e| e.into_inner());
    {
        let mut out = io::stdout().lock();
        if coord.rendered_lines > 0 {
            clear_footer_locked(&mut out, &mut coord.rendered_lines);
            let _ = out.flush();
        }
    }
    {
        let mut err = io::stderr().lock();
        let _ = writeln!(err, "{}", msg);
        let _ = err.flush();
    }
    if let Some(ui) = coord.active_ui.clone()
        && ui.live_active.load(Ordering::Relaxed)
    {
        let mut out = io::stdout().lock();
        draw_footer_locked(&mut out, &ui, &mut coord.rendered_lines);
        let _ = out.flush();
    }
}

fn refresh_footer_once() {
    let mut coord = term_lock().lock().unwrap_or_else(|e| e.into_inner());
    let Some(ui) = coord.active_ui.clone() else {
        return;
    };
    if !ui.live_active.load(Ordering::Relaxed) {
        return;
    }
    let mut out = io::stdout().lock();
    clear_footer_locked(&mut out, &mut coord.rendered_lines);
    draw_footer_locked(&mut out, &ui, &mut coord.rendered_lines);
    let _ = out.flush();
}

/// Configuration for the terminal UI layer.
#[derive(Debug, Clone)]
pub struct UiConfig {
    pub input_root: PathBuf,
    pub color: bool,
    pub live_progress: bool,
    pub show_skipped: bool,
    pub json: bool,
    pub quiet: bool,
}

/// Structured information displayed in the cohesive startup card.
pub struct StartupBanner<'a> {
    pub version: &'a str,
    pub input_display: String,
    pub is_network_fs: bool,
    pub ffmpeg_version: &'a str,
    pub encoder_label: String,
    pub encoder_detail: String,
    pub auto_cpu_fallback: bool,
    pub metric_label: &'a str,
    pub target_xpsnr: f64,
    pub max_crf: u8,
    pub min_compression_ratio: u8,
    pub preset: &'a str,
    pub audio_label: String,
    pub force: bool,
    pub pipeline_label: String,
    pub temp_dir_label: Option<String>,
    pub cache_label: Option<String>,
    pub dry_run: bool,
}

/// Unified terminal UI manager for formatting, live progress rendering, and summaries.
pub struct Ui {
    cfg: UiConfig,
    style: Style,
    started_at: Instant,
    live_active: AtomicBool,
    tick: AtomicUsize,

    // Global progress counters
    scan_done: AtomicBool,
    video_discovered: AtomicUsize,
    video_done: AtomicUsize,
    video_ok: AtomicUsize,
    video_skipped: AtomicUsize,
    video_failed: AtomicUsize,

    image_discovered: AtomicUsize,
    image_done: AtomicUsize,
    image_ok: AtomicUsize,
    image_skipped: AtomicUsize,
    image_failed: AtomicUsize,
    image_workers_active: AtomicUsize,
    image_started_at: Mutex<Option<Instant>>,

    saved_bytes: AtomicU64,
    hw_slots_limit: AtomicUsize,
    hw_slots_in_use: AtomicUsize,

    // Active video worker states (locked ONLY after TERM when rendering)
    video_workers: Mutex<BTreeMap<usize, WorkerEntry>>,
}

/// RAII guard that keeps the background live-dashboard ticker alive and guarantees clean
/// teardown (clearing the footer) on normal completion or early error return.
pub struct LiveDashboardGuard {
    ui: Arc<Ui>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for LiveDashboardGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        self.ui.deactivate_live_footer();
    }
}

impl Ui {
    pub fn new(cfg: UiConfig) -> Arc<Self> {
        let style = Style::new(cfg.color);
        Arc::new(Self {
            cfg,
            style,
            started_at: Instant::now(),
            live_active: AtomicBool::new(false),
            tick: AtomicUsize::new(0),
            scan_done: AtomicBool::new(false),
            video_discovered: AtomicUsize::new(0),
            video_done: AtomicUsize::new(0),
            video_ok: AtomicUsize::new(0),
            video_skipped: AtomicUsize::new(0),
            video_failed: AtomicUsize::new(0),
            image_discovered: AtomicUsize::new(0),
            image_done: AtomicUsize::new(0),
            image_ok: AtomicUsize::new(0),
            image_skipped: AtomicUsize::new(0),
            image_failed: AtomicUsize::new(0),
            image_workers_active: AtomicUsize::new(0),
            image_started_at: Mutex::new(None),
            saved_bytes: AtomicU64::new(0),
            hw_slots_limit: AtomicUsize::new(1),
            hw_slots_in_use: AtomicUsize::new(0),
            video_workers: Mutex::new(BTreeMap::new()),
        })
    }

    pub fn style(&self) -> Style {
        self.style
    }

    pub fn rel_path(&self, path: &Path) -> String {
        display_rel_path(path, &self.cfg.input_root)
    }

    pub fn elapsed(&self) -> Duration {
        self.started_at.elapsed()
    }

    fn should_print_human(&self) -> bool {
        !self.cfg.json && !self.cfg.quiet && current_level() >= LogLevel::Info
    }

    fn should_print_skipped_line(&self) -> bool {
        self.should_print_human()
            && (self.cfg.show_skipped || current_level() >= LogLevel::Debug)
    }

    /// Start the flicker-free bottom live dashboard (no-op in non-TTY / quiet / json / --no-progress).
    pub fn start_live_dashboard(self: &Arc<Self>) -> Option<LiveDashboardGuard> {
        if !self.cfg.live_progress || !self.should_print_human() {
            return None;
        }
        self.live_active.store(true, Ordering::Relaxed);
        {
            let mut coord = term_lock().lock().unwrap_or_else(|e| e.into_inner());
            coord.active_ui = Some(Arc::clone(self));
        }

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let ui_bg = Arc::clone(self);
        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                ui_bg.tick.fetch_add(1, Ordering::Relaxed);
                refresh_footer_once();
                thread::sleep(Duration::from_millis(120));
            }
        });

        Some(LiveDashboardGuard {
            ui: Arc::clone(self),
            stop,
            handle: Some(handle),
        })
    }

    fn deactivate_live_footer(&self) {
        self.live_active.store(false, Ordering::Relaxed);
        let mut coord = term_lock().lock().unwrap_or_else(|e| e.into_inner());
        let mut out = io::stdout().lock();
        clear_footer_locked(&mut out, &mut coord.rendered_lines);
        let _ = out.flush();
        coord.active_ui = None;
    }

    // ------------------------------------------------------------------------
    // Progress state hooks
    // ------------------------------------------------------------------------

    pub fn on_video_discovered(&self) {
        self.video_discovered.fetch_add(1, Ordering::Relaxed);
    }

    pub fn on_image_discovered(&self) {
        self.image_discovered.fetch_add(1, Ordering::Relaxed);
    }

    pub fn on_scan_finished(&self) {
        self.scan_done.store(true, Ordering::Relaxed);
    }

    pub fn video_discovered(&self) -> usize {
        self.video_discovered.load(Ordering::Relaxed)
    }

    pub fn image_discovered(&self) -> usize {
        self.image_discovered.load(Ordering::Relaxed)
    }

    pub fn set_hw_slots_limit(&self, limit: usize) {
        self.hw_slots_limit.store(limit.max(1), Ordering::Relaxed);
    }

    pub fn on_hw_slot_acquired(&self) {
        self.hw_slots_in_use.fetch_add(1, Ordering::Relaxed);
    }

    pub fn on_hw_slot_released(&self) {
        self.hw_slots_in_use
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(1))
            })
            .ok();
    }

    pub fn set_image_pool_active(&self, workers: usize) {
        self.image_workers_active.store(workers, Ordering::Relaxed);
        let mut started = self.image_started_at.lock().unwrap_or_else(|e| e.into_inner());
        if started.is_none() {
            *started = Some(Instant::now());
        }
    }

    pub fn set_image_pool_done(&self) {
        self.image_workers_active.store(0, Ordering::Relaxed);
    }

    pub fn set_video_worker(&self, worker_id: usize, path: &Path, stage: VideoStage) {
        let rel_path = self.rel_path(path);
        let mut workers = self.video_workers.lock().unwrap_or_else(|e| e.into_inner());
        workers.insert(
            worker_id,
            WorkerEntry {
                rel_path,
                stage,
                started_at: Instant::now(),
            },
        );
    }

    pub fn update_video_stage(&self, worker_id: usize, stage: VideoStage) {
        let mut workers = self.video_workers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = workers.get_mut(&worker_id) {
            entry.stage = stage;
        }
    }

    pub fn clear_video_worker(&self, worker_id: usize) {
        let mut workers = self.video_workers.lock().unwrap_or_else(|e| e.into_inner());
        workers.remove(&worker_id);
    }

    // ------------------------------------------------------------------------
    // Cohesive startup banner
    // ------------------------------------------------------------------------

    pub fn print_startup_banner(&self, info: &StartupBanner<'_>) {
        if !self.should_print_human() {
            return;
        }

        let s = self.style;
        let title = if info.dry_run {
            format!("Video Compressor v{} (Dry-Run 仅扫描模式)", info.version)
        } else {
            format!("Video Compressor v{}", info.version)
        };
        write_stdout_line(&s.bold_cyan(&title));

        let nfs_tag = if info.is_network_fs {
            format!(" {}", s.cyan("[网络存储: 本地暂存优化已就绪]"))
        } else {
            String::new()
        };
        write_stdout_line(&format!(
            "{} 输入路径: {}{}",
            s.dim("├─"),
            info.input_display,
            nfs_tag
        ));

        let fallback_tag = if info.auto_cpu_fallback {
            format!(" {}", s.yellow("(未检测到可用硬件，自动回退CPU)"))
        } else {
            String::new()
        };
        write_stdout_line(&format!(
            "{} 编码后端: {} {} {} FFmpeg {}{}",
            s.dim("├─"),
            s.bold(&info.encoder_label),
            s.dim(&info.encoder_detail),
            s.dim("|"),
            info.ffmpeg_version,
            fallback_tag
        ));

        let force_tag = if info.force {
            format!(" {} {}", s.dim("|"), s.yellow("--force 强制评估已HEVC/低BPP"))
        } else {
            String::new()
        };
        write_stdout_line(&format!(
            "{} 压缩策略: {} ≥ {:.1} dB {} Q≤{} {} 最小节省 ≥{}% {} 预设 {} {} 音频 {}{}",
            s.dim("├─"),
            info.metric_label,
            info.target_xpsnr,
            s.dim("|"),
            info.max_crf,
            s.dim("|"),
            info.min_compression_ratio,
            s.dim("|"),
            info.preset,
            s.dim("|"),
            info.audio_label,
            force_tag
        ));

        let has_tail = info.temp_dir_label.is_some() || info.cache_label.is_some();
        write_stdout_line(&format!(
            "{} 运行模式: {}",
            s.dim(if has_tail { "├─" } else { "└─" }),
            info.pipeline_label
        ));

        if let Some(temp_dir) = &info.temp_dir_label {
            write_stdout_line(&format!(
                "{} 临时目录: {}",
                s.dim(if info.cache_label.is_some() {
                    "├─"
                } else {
                    "└─"
                }),
                temp_dir
            ));
        }

        if let Some(cache) = &info.cache_label {
            write_stdout_line(&format!("{} 增量缓存: {}", s.dim("└─"), cache));
        }

        if !self.cfg.show_skipped && !info.dry_run && current_level() == LogLevel::Info {
            write_stdout_line(&s.dim("   提示: 跳过项默认折叠并汇总统计，使用 --show-skipped 可逐条显示"));
        }
        write_stdout_line("");
    }

    // ------------------------------------------------------------------------
    // Atomic single-line event reporting
    // ------------------------------------------------------------------------

    fn format_counter_badge(&self, kind: &str, done: usize, discovered: usize) -> String {
        let plus = if self.scan_done.load(Ordering::Relaxed) {
            ""
        } else {
            "+"
        };
        let total = discovered.max(done);
        self.style
            .cyan(&format!("[{} {}/{}{}]", kind, done, total, plus))
    }

    pub fn report_video_converted(&self, path: &Path, stats: &FileStats) {
        let done = self.video_done.fetch_add(1, Ordering::Relaxed) + 1;
        self.video_ok.fetch_add(1, Ordering::Relaxed);
        self.saved_bytes
            .fetch_add(stats.saved_bytes(), Ordering::Relaxed);
        if !self.should_print_human() {
            return;
        }
        let s = self.style;
        let badge = self.format_counter_badge("视频", done, self.video_discovered());
        let rel = self.rel_path(path);
        let detail = stats
            .detail
            .as_deref()
            .map(|d| format!("  {}", s.dim(d)))
            .unwrap_or_default();
        let line = format!(
            "{} {} {}{}  {} → {} {}  {}",
            s.bold_green("✓"),
            badge,
            rel,
            detail,
            format_size(stats.input_size),
            format_size(stats.output_size),
            s.bold_green(&format!("(-{:.1}%)", stats.savings_percent())),
            s.dim(&format_duration(stats.elapsed_secs()))
        );
        write_stdout_line(&line);
    }

    pub fn report_video_skipped(&self, path: &Path, reason: &str) {
        let done = self.video_done.fetch_add(1, Ordering::Relaxed) + 1;
        self.video_skipped.fetch_add(1, Ordering::Relaxed);
        if !self.should_print_skipped_line() {
            return;
        }
        let s = self.style;
        let badge = self.format_counter_badge("视频", done, self.video_discovered());
        let rel = self.rel_path(path);
        let line = format!(
            "{} {} {}  {}",
            s.dim("-"),
            badge,
            s.dim(&rel),
            s.dim(&format!("跳过: {}", reason))
        );
        write_stdout_line(&line);
    }

    pub fn report_video_failed(&self, path: &Path, error: &str) {
        let done = self.video_done.fetch_add(1, Ordering::Relaxed) + 1;
        self.video_failed.fetch_add(1, Ordering::Relaxed);
        let s = self.style;
        let badge = self.format_counter_badge("视频", done, self.video_discovered());
        let rel = self.rel_path(path);
        let first_line = error.lines().next().unwrap_or(error);
        let line = format!(
            "{} {} {}  {}",
            s.bold_red("✗"),
            badge,
            rel,
            s.red(&format!("失败: {}", first_line))
        );
        write_stderr_line(&line);
    }

    pub fn report_image_converted(&self, path: &Path, stats: &FileStats) {
        let done = self.image_done.fetch_add(1, Ordering::Relaxed) + 1;
        self.image_ok.fetch_add(1, Ordering::Relaxed);
        self.saved_bytes
            .fetch_add(stats.saved_bytes(), Ordering::Relaxed);
        if !self.should_print_human() {
            return;
        }
        let s = self.style;
        let badge = self.format_counter_badge("图片", done, self.image_discovered());
        let rel = self.rel_path(path);
        let line = format!(
            "{} {} {}  {} → {} {}  {}",
            s.bold_green("✓"),
            badge,
            rel,
            format_size(stats.input_size),
            format_size(stats.output_size),
            s.bold_green(&format!("(-{:.1}%)", stats.savings_percent())),
            s.dim(&format_duration(stats.elapsed_secs()))
        );
        write_stdout_line(&line);
    }

    pub fn report_image_skipped(&self, path: &Path, reason: &str) {
        let done = self.image_done.fetch_add(1, Ordering::Relaxed) + 1;
        self.image_skipped.fetch_add(1, Ordering::Relaxed);
        if !self.should_print_skipped_line() {
            return;
        }
        let s = self.style;
        let badge = self.format_counter_badge("图片", done, self.image_discovered());
        let rel = self.rel_path(path);
        let line = format!(
            "{} {} {}  {}",
            s.dim("-"),
            badge,
            s.dim(&rel),
            s.dim(&format!("跳过: {}", reason))
        );
        write_stdout_line(&line);
    }

    pub fn report_image_failed(&self, path: &Path, error: &str) {
        let done = self.image_done.fetch_add(1, Ordering::Relaxed) + 1;
        self.image_failed.fetch_add(1, Ordering::Relaxed);
        let s = self.style;
        let badge = self.format_counter_badge("图片", done, self.image_discovered());
        let rel = self.rel_path(path);
        let first_line = error.lines().next().unwrap_or(error);
        let line = format!(
            "{} {} {}  {}",
            s.bold_red("✗"),
            badge,
            rel,
            s.red(&format!("失败: {}", first_line))
        );
        write_stderr_line(&line);
    }

    pub fn report_warning(&self, path: Option<&Path>, msg: &str) {
        if !self.should_print_human() {
            return;
        }
        let s = self.style;
        let line = match path {
            Some(p) => format!("{} {}  {}", s.bold_yellow("⚠"), self.rel_path(p), s.yellow(msg)),
            None => format!("{} {}", s.bold_yellow("⚠"), s.yellow(msg)),
        };
        write_stdout_line(&line);
    }

    // ------------------------------------------------------------------------
    // Live multi-line dashboard rendering
    // ------------------------------------------------------------------------

    fn render_dashboard_lines(&self, term_cols: usize) -> Vec<String> {
        let max_cols = term_cols.saturating_sub(1).max(30);
        let s = self.style;
        let mut lines = Vec::with_capacity(MAX_VISIBLE_WORKERS + 4);

        let rule_len = max_cols.min(96);
        lines.push(s.dim(&"─".repeat(rule_len)));

        if is_shutdown_requested() {
            lines.push(truncate_ansi_cols(
                &s.bold_yellow("⚠ 收到中断信号，正在安全终止子进程并清理临时文件..."),
                max_cols,
            ));
            return lines;
        }

        let scan_done = self.scan_done.load(Ordering::Relaxed);
        let v_disc = self.video_discovered.load(Ordering::Relaxed);
        let v_done = self.video_done.load(Ordering::Relaxed);
        let i_disc = self.image_discovered.load(Ordering::Relaxed);
        let i_done = self.image_done.load(Ordering::Relaxed);
        let saved = self.saved_bytes.load(Ordering::Relaxed);
        let elapsed_secs = self.started_at.elapsed().as_secs_f64();

        let total_disc = (v_disc + i_disc).max(v_done + i_done);
        let total_done = v_done + i_done;

        let spinner = SPINNER_FRAMES[self.tick.load(Ordering::Relaxed) % SPINNER_FRAMES.len()];
        let plus = if scan_done { "" } else { "+" };

        let bar_prefix = if scan_done && total_disc > 0 {
            let ratio = (total_done as f64 / total_disc as f64).clamp(0.0, 1.0);
            let bar_w = if max_cols < 86 { 12 } else { 18 };
            let filled = (ratio * bar_w as f64).round() as usize;
            let bar = format!(
                "{}{}",
                s.cyan(&"█".repeat(filled)),
                s.dim(&"░".repeat(bar_w - filled))
            );
            format!(
                "{} [{}] {:>3.0}%",
                s.bold("进度"),
                bar,
                ratio * 100.0
            )
        } else {
            format!("{} {}", s.bold_cyan(spinner), s.bold("扫描并处理中"))
        };

        let mut summary_parts = Vec::with_capacity(5);
        if v_disc > 0 || v_done > 0 {
            summary_parts.push(format!("视频 {}/{}{}", v_done, v_disc.max(v_done), plus));
        }
        if i_disc > 0 || i_done > 0 {
            summary_parts.push(format!("图片 {}/{}{}", i_done, i_disc.max(i_done), plus));
        }
        if saved > 0 {
            summary_parts.push(s.green(&format!("已省 {}", format_size(saved))));
        }
        summary_parts.push(format_duration(elapsed_secs));

        if scan_done && total_done >= 2 && total_done < total_disc && elapsed_secs >= 2.0 {
            let rate = total_done as f64 / elapsed_secs;
            if rate > 0.0 {
                let eta = (total_disc - total_done) as f64 / rate;
                summary_parts.push(s.dim(&format!("剩 ~{}", format_duration(eta))));
            }
        }

        let header = if summary_parts.is_empty() {
            bar_prefix
        } else {
            format!("{}  {}", bar_prefix, summary_parts.join(" · "))
        };
        lines.push(truncate_ansi_cols(&header, max_cols));

        let hw_in_use = self.hw_slots_in_use.load(Ordering::Relaxed);
        let hw_limit = self.hw_slots_limit.load(Ordering::Relaxed);

        let workers_snapshot: Vec<(usize, WorkerEntry)> = {
            let workers = self.video_workers.lock().unwrap_or_else(|e| e.into_inner());
            workers
                .iter()
                .map(|(&id, entry)| (id, entry.clone()))
                .collect()
        };

        let path_budget = (max_cols / 3).clamp(18, 38);
        for (idx, (worker_id, entry)) in workers_snapshot.iter().enumerate() {
            if idx >= MAX_VISIBLE_WORKERS {
                let remaining = workers_snapshot.len() - MAX_VISIBLE_WORKERS;
                lines.push(s.dim(&format!("   … 另有 {} 个视频任务处理中", remaining)));
                break;
            }
            let short_path = truncate_middle_cols(&entry.rel_path, path_budget);
            let stage_txt = entry.stage.format_short(hw_in_use, hw_limit);
            let elapsed_tag = format_duration(entry.started_at.elapsed().as_secs_f64());
            let row = format!(
                " {} {} {}  {} {}",
                s.cyan("▸"),
                s.dim(&format!("[V{}]", worker_id + 1)),
                short_path,
                stage_txt,
                s.dim(&format!("({})", elapsed_tag))
            );
            lines.push(truncate_ansi_cols(&row, max_cols));
        }

        let img_workers = self.image_workers_active.load(Ordering::Relaxed);
        if img_workers > 0 {
            let i_ok = self.image_ok.load(Ordering::Relaxed);
            let i_skip = self.image_skipped.load(Ordering::Relaxed);
            let i_fail = self.image_failed.load(Ordering::Relaxed);
            let img_elapsed = self
                .image_started_at
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or(0.0);
            let rate_str = if i_done > 0 && img_elapsed >= 0.5 {
                format!(" · {:.1}/s", i_done as f64 / img_elapsed)
            } else {
                String::new()
            };
            let fail_str = if i_fail > 0 {
                format!(" · {}", s.red(&format!("失败 {}", i_fail)))
            } else {
                String::new()
            };
            let row = format!(
                " {} {} {} 线程处理中 · {}/{}{}{} · 成功 {} · 跳过 {}{}",
                s.cyan("▸"),
                s.dim("[图]"),
                img_workers,
                i_done,
                i_disc.max(i_done),
                plus,
                rate_str,
                i_ok,
                i_skip,
                fail_str
            );
            lines.push(truncate_ansi_cols(&row, max_cols));
        }

        lines
    }

    // ------------------------------------------------------------------------
    // Rich final summary
    // ------------------------------------------------------------------------

    pub fn print_summary(&self, stats: &ConversionStats, elapsed: Duration, interrupted: bool) {
        if !self.should_print_human() {
            return;
        }
        let s = self.style;
        let combined = stats.combined();
        let status_label = if interrupted {
            s.bold_yellow("收到中断信号，已优雅停止")
        } else {
            s.bold_green("压缩完成")
        };

        write_stdout_line("");
        write_stdout_line(&format!(
            "{} {} {} {}",
            s.dim("══════════"),
            status_label,
            s.dim(&format!("(总耗时 {})", format_duration(elapsed.as_secs_f64()))),
            s.dim("══════════")
        ));

        self.print_category_block("视频", &stats.video);
        self.print_category_block("图片", &stats.image);

        let total_line = format!(
            "总计: {} | {} | {}",
            s.green(&format!("成功 {}", combined.successful)),
            s.dim(&format!("跳过 {}", combined.skipped)),
            if combined.failed > 0 {
                s.red(&format!("失败 {}", combined.failed))
            } else {
                s.dim("失败 0")
            }
        );
        write_stdout_line(&total_line);

        if combined.total_input_size > 0 {
            write_stdout_line(&format!(
                "空间: {} → {}  {} {}",
                format_size(combined.total_input_size),
                format_size(combined.total_output_size),
                s.bold_green(&format!("释放 {}", format_size(combined.saved_bytes()))),
                s.green(&format!("({:.1}% 节省)", combined.savings_percent()))
            ));
        }

        if !combined.failures.is_empty() {
            write_stdout_line("");
            write_stdout_line(&s.bold_red(&format!("失败明细 ({} 项):", combined.failures.len())));
            for fail in combined.failures.iter().take(MAX_FAILURE_RECAP) {
                let first_line = fail.error.lines().next().unwrap_or(&fail.error);
                let kind = if fail.media_type == "video" {
                    "视频"
                } else {
                    "图片"
                };
                write_stdout_line(&format!(
                    "  {} [{}] {} — {}",
                    s.red("✗"),
                    kind,
                    self.rel_path(&fail.path),
                    first_line
                ));
            }
            if combined.failures.len() > MAX_FAILURE_RECAP {
                write_stdout_line(&s.dim(&format!(
                    "  … 其余 {} 项失败已省略 (完整明细可使用 --json 导出)",
                    combined.failures.len() - MAX_FAILURE_RECAP
                )));
            }
        }

        write_stdout_line(&s.dim(&"═".repeat(52)));
    }

    fn print_category_block(&self, label: &str, stats: &MediaStats) {
        if stats.total_processed() == 0 {
            return;
        }
        let s = self.style;
        let skip_breakdown = {
            let items = stats.sorted_skip_reasons();
            if items.is_empty() {
                String::new()
            } else {
                let detail = items
                    .into_iter()
                    .map(|(k, v)| format!("{} {}", k, v))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(" ({})", detail)
            }
        };

        write_stdout_line(&format!(
            "{}: {} | {} | {}",
            s.bold(label),
            s.green(&format!("成功 {}", stats.successful)),
            s.dim(&format!("跳过 {}{}", stats.skipped, skip_breakdown)),
            if stats.failed > 0 {
                s.red(&format!("失败 {}", stats.failed))
            } else {
                s.dim("失败 0")
            }
        ));

        if stats.total_input_size > 0 {
            write_stdout_line(&format!(
                "      {} → {}  释放 {} ({:.1}%)",
                format_size(stats.total_input_size),
                format_size(stats.total_output_size),
                format_size(stats.saved_bytes()),
                stats.savings_percent()
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::str_display_width;

    #[test]
    fn dashboard_lines_respect_terminal_width_without_wrapping() {
        let ui = Ui::new(UiConfig {
            input_root: PathBuf::from("/mnt/nas/media"),
            color: true,
            live_progress: false,
            show_skipped: false,
            json: false,
            quiet: false,
        });
        ui.on_video_discovered();
        ui.on_video_discovered();
        ui.on_scan_finished();
        ui.set_video_worker(
            0,
            Path::new("/mnt/nas/media/2025/旅行视频/超级长的测试文件名_4K_HDR_10bit.mov"),
            VideoStage::Encoding {
                percent: Some(64.5),
                speed: Some(4.8),
                written_bytes: 215 * 1024 * 1024,
                predicted_bytes: Some(330 * 1024 * 1024),
                eta_secs: Some(14.0),
            },
        );
        ui.set_image_pool_active(6);

        for width in [60, 80, 120] {
            let lines = ui.render_dashboard_lines(width);
            assert!(lines.len() >= 3);
            for line in lines {
                assert!(
                    str_display_width(&line) < width,
                    "line exceeded width {}: {}",
                    width,
                    line
                );
            }
        }
    }

    #[test]
    fn video_stage_formatting_handles_percent_and_bytes_modes() {
        let with_pct = VideoStage::Encoding {
            percent: Some(42.3),
            speed: Some(3.2),
            written_bytes: 100 * 1024 * 1024,
            predicted_bytes: Some(250 * 1024 * 1024),
            eta_secs: Some(35.0),
        }
        .format_short(1, 2);
        assert!(with_pct.contains("42.3%"));
        assert!(with_pct.contains("3.2x"));
        assert!(with_pct.contains("100.00 MB"));
        assert!(with_pct.contains("剩 ~35.0s"));

        let slow_pct = VideoStage::Encoding {
            percent: Some(59.4),
            speed: Some(0.23),
            written_bytes: 2 * 1024 * 1024 * 1024,
            predicted_bytes: None,
            eta_secs: Some(3600.0),
        }
        .format_short(1, 1);
        assert!(slow_pct.contains("59.4%"));
        assert!(slow_pct.contains("0.23x"));

        let bytes_only = VideoStage::Encoding {
            percent: None,
            speed: None,
            written_bytes: 50 * 1024 * 1024,
            predicted_bytes: Some(120 * 1024 * 1024),
            eta_secs: None,
        }
        .format_short(2, 2);
        assert!(bytes_only.contains("50.00 MB/~120.00 MB"));
    }
}
