mod config;
mod encoder;
mod ffmpeg;
mod image;
mod logging;
mod model;
mod scanner;
mod scheduler;
mod signal;
mod state;
mod ui;
mod utils;
mod video;
mod webp_mux;

use anyhow::Result;
use clap::Parser;
use config::{
    DEFAULT_GPU_HW_CONCURRENT, DEFAULT_HW_CONCURRENT, DEFAULT_JETSON_HW_CONCURRENT, EncoderConfig,
    EncoderType, HardwareCapabilities, MAX_AUTO_GPU_CONCURRENT, VideoConfig,
};
use crossbeam_channel::{Receiver, bounded, unbounded};
use ffmpeg::{check_ffmpeg, detect_hardware_capabilities, parse_encoder_arg, resolve_encoder_type};
use logging::{ColorMode, LogLevel, set_json_mode, set_log_level};
use model::{ConversionStats, JsonReportContext, MediaItem, MediaStats, ProcessResult};
use scanner::scan_media_streaming;
use scheduler::{VideoJobOptions, resolve_video_pool_shape, run_video_pool};
use signal::{install_signal_handlers, is_shutdown_requested};
use state::StateCache;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use ui::{StartupBanner, Ui, UiConfig};
use utils::{
    configure_temp_dir, format_duration, get_image_output_path, get_output_path,
    is_network_filesystem, staging_temp_dir,
};

/// Video & image compression tool - hardware-accelerated perceptual H.265 compression & WebP conversion
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Input directory or file path
    #[arg(short, long)]
    input: PathBuf,

    /// Maximum quality knob (CRF/CQ/QP cap) during perceptual quality search
    #[arg(long, default_value = "34")]
    max_crf: u8,

    /// Minimum net size saving percentage required to replace original (output is ALWAYS strictly smaller than input)
    #[arg(long, default_value = "15")]
    min_compression_ratio: u8,

    /// Target perceptual XPSNR quality threshold in dB (higher = closer to visually lossless, recommended 41.0-43.5)
    #[arg(long, default_value = "42.0")]
    target_xpsnr: f64,

    /// Video encoder preset (auto: fast on Jetson, medium elsewhere; or ultrafast/fast/medium/slow/p1-p7)
    #[arg(long, default_value = "auto")]
    preset: String,

    /// Video encoder type (auto, gpu, jetson, jetson-gst, qsv, vaapi, amf, videotoolbox, cpu)
    #[arg(long, default_value = "auto")]
    encoder: String,

    /// Audio encoding target bitrate (kbps); set to 0 to always copy original audio.
    /// Compatible audio already at or below this bitrate is copied losslessly automatically.
    #[arg(short, long, default_value = "128")]
    audio_bitrate: u32,

    /// Scan only without executing conversion
    #[arg(long, default_value = "false")]
    dry_run: bool,

    /// Max concurrent jobs (0 = auto: GPU 4/card up to 8, Jetson 1, other HW 2, CPU 1, images min(cpus, 8))
    #[arg(short, long, default_value = "0")]
    jobs: usize,

    /// Force serial processing (disable parallel encoding & concurrent image pipeline)
    #[arg(long, default_value = "false")]
    serial: bool,

    /// Optional directory for local temporary and NFS staging files (defaults to $TMPDIR / system temp dir)
    #[arg(long)]
    temp_dir: Option<PathBuf>,

    /// Log verbosity level (quiet, info, debug)
    #[arg(long, default_value = "info")]
    log_level: String,

    /// Quiet mode: suppress normal stdout output (shorthand for --log-level quiet; errors still print to stderr)
    #[arg(short = 'q', long, default_value = "false")]
    quiet: bool,

    /// Control ANSI color output (auto, always, never)
    #[arg(long, default_value = "auto")]
    color: String,

    /// Disable live multi-line TTY progress dashboard
    #[arg(long, default_value = "false")]
    no_progress: bool,

    /// Print individual skipped files (by default skipped items are folded into live counters and final breakdown)
    #[arg(long, default_value = "false")]
    show_skipped: bool,

    /// Emit machine-readable JSON summary to stdout (suppresses human-readable stdout logs)
    #[arg(long, default_value = "false")]
    json: bool,

    /// Optional persistent skip-cache file to avoid re-probing unchanged skipped files
    #[arg(long)]
    state_file: Option<PathBuf>,

    /// Force re-encoding without pre-skipping already HEVC/AV1/VP9 or low-BPP videos
    /// (still strictly guarantees output is smaller than input)
    #[arg(
        short = 'f',
        long = "force",
        alias = "reencode-hevc",
        default_value = "false"
    )]
    force: bool,
}

const DEFAULT_MAX_IMAGE_WORKERS: usize = 8;
const CHANNEL_CAPACITY: usize = 256;

fn resolve_image_workers(jobs_arg: usize, serial: bool, concurrent_with_video: bool) -> usize {
    if serial {
        return 1;
    }
    if jobs_arg > 0 {
        return jobs_arg;
    }
    let cpus = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if concurrent_with_video {
        cpus.saturating_sub(2).clamp(1, DEFAULT_MAX_IMAGE_WORKERS)
    } else {
        cpus.min(DEFAULT_MAX_IMAGE_WORKERS)
    }
}

fn resolve_video_jobs(
    encoder_type: EncoderType,
    caps: &HardwareCapabilities,
    jobs_arg: usize,
    serial: bool,
) -> usize {
    if serial {
        return 1;
    }
    if jobs_arg > 0 {
        return jobs_arg;
    }
    match encoder_type {
        EncoderType::Gpu => {
            (caps.nvenc_gpu_count.max(1) * DEFAULT_GPU_HW_CONCURRENT).min(MAX_AUTO_GPU_CONCURRENT)
        }
        EncoderType::JetsonGst => DEFAULT_JETSON_HW_CONCURRENT,
        EncoderType::Cpu => 1,
        _ => DEFAULT_HW_CONCURRENT,
    }
}

fn build_cache_fingerprint(encoder_type: EncoderType, resolved_preset: &str, args: &Args) -> String {
    format!(
        "v2|enc={}|xpsnr={:.1}|min={}|maxq={}|preset={}|audio={}|force={}",
        encoder_type.short_id(),
        args.target_xpsnr,
        args.min_compression_ratio,
        args.max_crf,
        resolved_preset,
        args.audio_bitrate,
        args.force as u8
    )
}

/// Process images from a streaming channel using a fixed worker pool.
fn run_image_pool(
    work_rx: Receiver<PathBuf>,
    num_workers: usize,
    state_cache: Option<Arc<StateCache>>,
    ui: Arc<Ui>,
) -> MediaStats {
    let mut stats = MediaStats::default();
    let workers_count = num_workers.max(1);
    ui.set_image_pool_active(workers_count);

    let (result_tx, result_rx) = unbounded::<(PathBuf, Result<ProcessResult>)>();

    let workers: Vec<_> = (0..workers_count)
        .map(|_| {
            let rx = work_rx.clone();
            let tx = result_tx.clone();
            let cache = state_cache.clone();
            thread::spawn(move || {
                while let Ok(path) = rx.recv() {
                    if is_shutdown_requested() {
                        break;
                    }
                    let _ = tx.send((path.clone(), image::process_image(&path, cache.as_deref())));
                }
            })
        })
        .collect();

    drop(work_rx);
    drop(result_tx);

    while let Ok((image_path, process_result)) = result_rx.recv() {
        match process_result {
            Ok(ProcessResult::Converted(file_stats)) => {
                stats.record_converted(&file_stats);
                ui.report_image_converted(&image_path, &file_stats);
            }
            Ok(ProcessResult::Skipped(reason)) => {
                stats.record_skipped_reason(&reason);
                ui.report_image_skipped(&image_path, &reason);
            }
            Err(e) => {
                let err_msg = e.to_string();
                stats.record_failed_detail("image", image_path.clone(), err_msg.clone());
                ui.report_image_failed(&image_path, &err_msg);
            }
        }
    }

    for worker in workers {
        let _ = worker.join();
    }
    ui.set_image_pool_done();
    stats
}

fn write_json_stdout(json: &str) {
    let mut out = io::stdout().lock();
    let _ = out.write_all(json.as_bytes());
    let _ = out.flush();
}

fn main() -> Result<()> {
    let args = Args::parse();
    let log_level = if args.quiet {
        LogLevel::Quiet
    } else {
        LogLevel::parse(&args.log_level)?
    };
    let color_mode = ColorMode::parse(&args.color)?;

    set_log_level(log_level);
    set_json_mode(args.json);
    install_signal_handlers();

    if !args.input.exists() {
        anyhow::bail!("输入目录不存在: {}", args.input.display());
    }

    if let Some(ref temp_dir) = args.temp_dir {
        configure_temp_dir(temp_dir.clone())?;
    }

    let requested_encoder = parse_encoder_arg(&args.encoder)?;
    let capabilities = detect_hardware_capabilities(requested_encoder)?;
    let (encoder_type, auto_cpu_fallback) = resolve_encoder_type(requested_encoder, &capabilities);
    let runtime_info = check_ffmpeg(encoder_type, &capabilities)?;
    let resolved_preset = if args.preset.eq_ignore_ascii_case("auto") {
        encoder_type.default_preset().to_string()
    } else {
        args.preset.clone()
    };

    let video_jobs = resolve_video_jobs(encoder_type, &capabilities, args.jobs, args.serial);
    let concurrent_images = encoder_type.is_hardware() && !args.serial;
    let image_workers = resolve_image_workers(args.jobs, args.serial, concurrent_images);
    let (hw_slots, video_workers, use_hw_slots) =
        resolve_video_pool_shape(encoder_type, video_jobs, args.serial);

    let state_cache = match &args.state_file {
        Some(path) => {
            let cache = StateCache::open_with_fingerprint(
                path,
                build_cache_fingerprint(encoder_type, &resolved_preset, &args),
            )?;
            Some(Arc::new(cache))
        }
        None => None,
    };

    let is_tty = io::stdout().is_terminal();
    let color_enabled = !args.json && color_mode.should_color_stdout();
    let live_progress =
        is_tty && !args.no_progress && !args.json && !args.dry_run && log_level >= LogLevel::Info;

    let ui = Ui::new(UiConfig {
        input_root: args.input.clone(),
        color: color_enabled,
        live_progress,
        show_skipped: args.show_skipped,
        json: args.json,
        quiet: log_level == LogLevel::Quiet,
    });

    let pipeline_label = if args.dry_run {
        "单次流式扫描 (仅预览输出映射，不执行转码)".to_string()
    } else if use_hw_slots && concurrent_images {
        format!(
            "异构并行 (视频 {} 硬件槽 / {} 工作线程 + 图片 {} 线程)",
            hw_slots, video_workers, image_workers
        )
    } else if args.serial {
        "串行模式 (视频 1 线程 → 图片 1 线程)".to_string()
    } else {
        format!(
            "顺序流水线 (视频 {} 线程 → 图片 {} 线程)",
            video_workers, image_workers
        )
    };

    let audio_label = if args.audio_bitrate == 0 {
        "强制直拷".to_string()
    } else {
        format!("{}kbps AAC (低码率直拷)", args.audio_bitrate)
    };

    let cache_label = args.state_file.as_ref().map(|p| {
        let len = state_cache.as_deref().map(StateCache::len).unwrap_or(0);
        format!("{} ({} 条已加载)", p.display(), len)
    });

    let is_net_fs = is_network_filesystem(&args.input);
    let temp_dir_label = (args.temp_dir.is_some() || is_net_fs || encoder_type == EncoderType::JetsonGst)
        .then(|| staging_temp_dir().display().to_string());

    let preset_display = if args.preset.eq_ignore_ascii_case("auto") {
        format!("{} (自动)", resolved_preset)
    } else {
        resolved_preset.clone()
    };

    ui.print_startup_banner(&StartupBanner {
        version: env!("CARGO_PKG_VERSION"),
        input_display: args.input.display().to_string(),
        is_network_fs: is_net_fs,
        ffmpeg_version: &runtime_info.ffmpeg_version,
        encoder_label: encoder_type.display_name().to_string(),
        encoder_detail: runtime_info.encoder_detail,
        auto_cpu_fallback,
        metric_label: runtime_info.metric_label,
        target_xpsnr: args.target_xpsnr,
        max_crf: args.max_crf,
        min_compression_ratio: args.min_compression_ratio,
        preset: &preset_display,
        audio_label,
        force: args.force,
        pipeline_label,
        temp_dir_label,
        cache_label,
        dry_run: args.dry_run,
    });

    if args.dry_run {
        let (mut video_count, mut image_count) = (0usize, 0usize);
        let style = ui.style();
        scan_media_streaming(&args.input, |item| match item {
            MediaItem::Video(path) => {
                video_count += 1;
                if !args.json && log_level >= LogLevel::Info {
                    let src = ui.rel_path(&path);
                    let dst = ui.rel_path(&get_output_path(&path));
                    ui::write_stdout_line(&format!(
                        "{} {} {} {}",
                        style.cyan(&format!("[视频 {:>4}]", video_count)),
                        src,
                        style.dim("→"),
                        style.green(&dst)
                    ));
                }
            }
            MediaItem::Image(path) => {
                image_count += 1;
                if !args.json && log_level >= LogLevel::Info {
                    let src = ui.rel_path(&path);
                    let dst = ui.rel_path(&get_image_output_path(&path));
                    ui::write_stdout_line(&format!(
                        "{} {} {} {}",
                        style.cyan(&format!("[图片 {:>4}]", image_count)),
                        src,
                        style.dim("→"),
                        style.green(&dst)
                    ));
                }
            }
        });

        if args.json {
            let empty = ConversionStats::default();
            let json = empty.to_json_report(&JsonReportContext {
                input: &args.input.to_string_lossy(),
                encoder: encoder_type.short_id(),
                dry_run: true,
                interrupted: false,
                elapsed: ui.elapsed(),
                discovered_videos: video_count,
                discovered_images: image_count,
            });
            write_json_stdout(&json);
        } else if log_level >= LogLevel::Info {
            ui::write_stdout_line("");
            ui::write_stdout_line(&format!(
                "{} 共发现 {} 个视频，{} 个图片 {}",
                style.bold_green("扫描完成:"),
                video_count,
                image_count,
                style.dim(&format!("(耗时 {})", format_duration(ui.elapsed().as_secs_f64())))
            ));
        }
        return Ok(());
    }

    let video_options = VideoJobOptions {
        video: VideoConfig {
            encoder: EncoderConfig {
                encoder_type,
                preset: resolved_preset,
                capabilities,
                target_xpsnr: args.target_xpsnr,
            },
            max_crf: args.max_crf,
            min_compression_ratio: args.min_compression_ratio,
            audio_bitrate: args.audio_bitrate,
            force: args.force,
        },
        max_concurrency: video_jobs,
        serial: args.serial,
        state_cache: state_cache.clone(),
        ui: Arc::clone(&ui),
    };

    let dashboard_guard = ui.start_live_dashboard();

    let mut results = ConversionStats::default();
    let (video_tx, video_rx) = bounded::<PathBuf>(CHANNEL_CAPACITY);

    let (image_tx, image_handle) = if concurrent_images {
        let (tx, rx) = bounded::<PathBuf>(CHANNEL_CAPACITY);
        let img_cache = state_cache.clone();
        let img_ui = Arc::clone(&ui);
        let handle = thread::spawn(move || run_image_pool(rx, image_workers, img_cache, img_ui));
        (Some(tx), Some(handle))
    } else {
        (None, None)
    };

    let scan_input = args.input.clone();
    let scan_ui = Arc::clone(&ui);
    let scan_handle = thread::spawn(move || {
        let mut deferred_images = Vec::new();
        scan_media_streaming(&scan_input, |item| {
            if is_shutdown_requested() {
                return;
            }
            match item {
                MediaItem::Video(path) => {
                    scan_ui.on_video_discovered();
                    let _ = video_tx.send(path);
                }
                MediaItem::Image(path) => {
                    scan_ui.on_image_discovered();
                    if let Some(ref tx) = image_tx {
                        let _ = tx.send(path);
                    } else {
                        deferred_images.push(path);
                    }
                }
            }
        });
        scan_ui.on_scan_finished();
        deferred_images
    });

    run_video_pool(video_rx, &video_options, &mut results.video)?;

    let deferred_images = scan_handle.join().unwrap_or_default();
    if let Some(handle) = image_handle {
        if let Ok(image_stats) = handle.join() {
            results.image = image_stats;
        }
    } else if !deferred_images.is_empty() && !is_shutdown_requested() {
        let (img_tx, img_rx) = unbounded::<PathBuf>();
        for path in deferred_images {
            let _ = img_tx.send(path);
        }
        drop(img_tx);
        results.image = run_image_pool(img_rx, image_workers, state_cache, Arc::clone(&ui));
    }

    drop(dashboard_guard);

    let elapsed = ui.elapsed();
    let interrupted = is_shutdown_requested();

    if args.json {
        let json = results.to_json_report(&JsonReportContext {
            input: &args.input.to_string_lossy(),
            encoder: encoder_type.short_id(),
            dry_run: false,
            interrupted,
            elapsed,
            discovered_videos: ui.video_discovered(),
            discovered_images: ui.image_discovered(),
        });
        write_json_stdout(&json);
    } else {
        ui.print_summary(&results, elapsed, interrupted);
    }

    Ok(())
}
