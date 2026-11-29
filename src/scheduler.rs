use crate::config::{EncoderType, VideoConfig};
use crate::encoder::{HwSlotPool, is_nvenc_session_limit_error};
use crate::model::{FileStats, MediaStats, ProcessResult};
use crate::signal::is_shutdown_requested;
use crate::state::StateCache;
use crate::ui::Ui;
use crate::video::process_video;
use anyhow::Result;
use crossbeam_channel::{Receiver, unbounded};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

#[derive(Debug)]
enum TaskResult {
    Completed { path: PathBuf, stats: FileStats },
    Skipped { path: PathBuf, reason: String },
    Failed { path: PathBuf, error: String },
}

/// Bundled options for the unified video processing pool.
#[derive(Clone)]
pub struct VideoJobOptions {
    pub video: VideoConfig,
    pub max_concurrency: usize,
    pub serial: bool,
    pub state_cache: Option<Arc<StateCache>>,
    pub ui: Arc<Ui>,
}

/// Compute `(hw_slots, worker_threads)` for the video pool so startup display and runtime match.
pub fn resolve_video_pool_shape(
    encoder_type: EncoderType,
    max_concurrency: usize,
    serial: bool,
) -> (usize, usize, bool) {
    let use_hw_slots = encoder_type.is_hardware() && !serial;
    let hw_slots = if serial { 1 } else { max_concurrency.max(1) };
    let workers = if use_hw_slots {
        (hw_slots + 2).min(hw_slots.saturating_mul(2).max(2))
    } else {
        hw_slots
    };
    (hw_slots, workers, use_hw_slots)
}

/// Unified video worker pool supporting all backends:
/// - **Hardware (`!serial`)**: decoupled `HwSlotPool` (`hw_slots` active hardware encodes + extra
///   prefetch/XPSNR workers to keep hardware silicon continuously fed with zero I/O bubbles).
/// - **Desktop NVENC**: round-robin multi-GPU dispatch + automatic session-limit slot shrinking
///   and retry (up to 2 attempts).
/// - **CPU / `--serial`**: direct fixed-size worker pool without slot decoupling.
pub fn run_video_pool(
    video_rx: Receiver<PathBuf>,
    options: &VideoJobOptions,
    video_stats: &mut MediaStats,
) -> Result<()> {
    let encoder_type = options.video.encoder.encoder_type;
    let is_nvenc = encoder_type == EncoderType::Gpu;
    let (hw_slots_count, workers_count, use_hw_slots) =
        resolve_video_pool_shape(encoder_type, options.max_concurrency, options.serial);

    let gpu_count = options.video.encoder.capabilities.nvenc_gpu_count.max(1);
    let hw_slots =
        use_hw_slots.then(|| Arc::new(HwSlotPool::with_ui(hw_slots_count, Arc::clone(&options.ui))));
    let next_gpu = Arc::new(AtomicUsize::new(0));
    let (result_tx, result_rx) = unbounded::<TaskResult>();

    let mut workers = Vec::with_capacity(workers_count);
    for worker_id in 0..workers_count {
        let rx = video_rx.clone();
        let tx = result_tx.clone();
        let opts = options.clone();
        let slots = hw_slots.clone();
        let gpu_rr = next_gpu.clone();

        workers.push(thread::spawn(move || {
            while let Ok(video_path) = rx.recv() {
                if is_shutdown_requested() {
                    break;
                }
                let mut retries = 0u8;
                let task_result = loop {
                    let observed_limit = slots.as_deref().map(HwSlotPool::limit).unwrap_or(1);
                    let gpu_idx = is_nvenc
                        .then(|| gpu_rr.fetch_add(1, Ordering::Relaxed) % gpu_count);
                    match process_video(
                        &video_path,
                        &opts.video,
                        gpu_idx,
                        slots.as_deref(),
                        opts.state_cache.as_deref(),
                        Some(&opts.ui),
                        worker_id,
                    ) {
                        Ok(ProcessResult::Converted(stats)) => {
                            break TaskResult::Completed {
                                path: video_path,
                                stats,
                            };
                        }
                        Ok(ProcessResult::Skipped(reason)) => {
                            break TaskResult::Skipped {
                                path: video_path,
                                reason,
                            };
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            if is_nvenc
                                && retries < 2
                                && !is_shutdown_requested()
                                && is_nvenc_session_limit_error(&msg)
                            {
                                retries += 1;
                                if let Some(pool) = slots.as_deref() {
                                    let new_cap = pool.shrink_below(observed_limit);
                                    opts.ui.report_warning(
                                        Some(&video_path),
                                        &format!(
                                            "检测到 NVENC 会话上限，自动降并发至 {} 并重试 ({}/2)",
                                            new_cap, retries
                                        ),
                                    );
                                }
                                continue;
                            }
                            break TaskResult::Failed {
                                path: video_path,
                                error: msg,
                            };
                        }
                    }
                };
                opts.ui.clear_video_worker(worker_id);
                let _ = tx.send(task_result);
            }
        }));
    }
    drop(video_rx);
    drop(result_tx);

    while let Ok(task_result) = result_rx.recv() {
        match task_result {
            TaskResult::Completed { path, stats } => {
                video_stats.record_converted(&stats);
                options.ui.report_video_converted(&path, &stats);
            }
            TaskResult::Skipped { path, reason } => {
                video_stats.record_skipped_reason(&reason);
                options.ui.report_video_skipped(&path, &reason);
            }
            TaskResult::Failed { path, error } => {
                video_stats.record_failed_detail("video", path.clone(), error.clone());
                options.ui.report_video_failed(&path, &error);
            }
        }
    }

    for worker in workers {
        let _ = worker.join();
    }
    Ok(())
}
