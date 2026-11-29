use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

/// Single media item discovered by the unified scanner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaItem {
    Video(PathBuf),
    Image(PathBuf),
}

/// Outcome of processing a single media file.
#[derive(Debug)]
pub enum ProcessResult {
    Converted(FileStats),
    Skipped(String),
}

/// Size and metadata stats for one converted file.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FileStats {
    pub input_size: u64,
    pub output_size: u64,
    pub elapsed_ms: u64,
    /// Optional concise encoding summary (e.g. `"h264→hevc Q28 XPSNR=42.31dB"`).
    pub detail: Option<String>,
}

impl FileStats {
    pub fn new(input_size: u64, output_size: u64, elapsed: Duration) -> Self {
        Self {
            input_size,
            output_size,
            elapsed_ms: elapsed.as_millis() as u64,
            detail: None,
        }
    }

    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }

    pub fn saved_bytes(&self) -> u64 {
        self.input_size.saturating_sub(self.output_size)
    }

    pub fn savings_percent(&self) -> f64 {
        savings_percent(self.input_size, self.output_size)
    }

    pub fn elapsed_secs(&self) -> f64 {
        self.elapsed_ms as f64 / 1000.0
    }
}

/// Recorded failure details for end-of-run recap and JSON reporting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailureRecord {
    pub media_type: &'static str,
    pub path: PathBuf,
    pub error: String,
}

/// Map a verbose skip reason string into a concise summary bucket.
pub fn classify_skip_reason(reason: &str) -> &'static str {
    if reason.ends_with("(缓存)") {
        "缓存命中"
    } else if reason.contains("已是H.265")
        || reason.contains("已是AV1")
        || reason.contains("已是VP9")
    {
        "已是现代编码"
    } else if reason.contains("BPP") {
        "源码率已极低"
    } else if reason.contains("提前熔断") {
        "编码期熔断"
    } else if reason.contains("预估体积将膨胀") || reason.contains("预估节省") {
        "预估省空间不足"
    } else if reason.contains("WebP更大") || reason.contains("体积未变小") {
        "输出未变小"
    } else if reason.contains("收益过小") || reason.contains("实际节省") {
        "实际节省不足"
    } else if reason.contains("目标已存在") {
        "目标已存在"
    } else if reason.contains("动画GIF") {
        "动画GIF"
    } else if reason.contains("尺寸上限") {
        "尺寸超限"
    } else if reason.contains("10-bit/HDR") {
        "HDR保护"
    } else {
        "其他"
    }
}

/// Aggregate statistics for a single media category (video or image).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct MediaStats {
    pub successful: usize,
    pub skipped: usize,
    pub failed: usize,
    pub total_input_size: u64,
    pub total_output_size: u64,
    pub skip_reasons: BTreeMap<String, usize>,
    pub failures: Vec<FailureRecord>,
}

impl MediaStats {
    pub fn record_converted(&mut self, stats: &FileStats) {
        self.successful += 1;
        self.total_input_size += stats.input_size;
        self.total_output_size += stats.output_size;
    }

    pub fn record_skipped_reason(&mut self, reason: &str) {
        self.skipped += 1;
        let bucket = classify_skip_reason(reason);
        *self.skip_reasons.entry(bucket.to_string()).or_insert(0) += 1;
    }

    pub fn record_failed_detail(&mut self, media_type: &'static str, path: PathBuf, error: String) {
        self.failed += 1;
        self.failures.push(FailureRecord {
            media_type,
            path,
            error,
        });
    }

    pub fn total_processed(&self) -> usize {
        self.successful + self.skipped + self.failed
    }

    pub fn saved_bytes(&self) -> u64 {
        self.total_input_size
            .saturating_sub(self.total_output_size)
    }

    pub fn savings_percent(&self) -> f64 {
        savings_percent(self.total_input_size, self.total_output_size)
    }

    /// Return skip reasons sorted by descending frequency.
    pub fn sorted_skip_reasons(&self) -> Vec<(&str, usize)> {
        let mut items: Vec<(&str, usize)> = self
            .skip_reasons
            .iter()
            .map(|(k, &v)| (k.as_str(), v))
            .collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        items
    }
}

/// Combined statistics across videos and images.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ConversionStats {
    pub video: MediaStats,
    pub image: MediaStats,
}

impl ConversionStats {
    pub fn combined(&self) -> MediaStats {
        let mut skip_reasons = self.video.skip_reasons.clone();
        for (k, &v) in &self.image.skip_reasons {
            *skip_reasons.entry(k.clone()).or_insert(0) += v;
        }
        let mut failures = Vec::with_capacity(self.video.failures.len() + self.image.failures.len());
        failures.extend(self.video.failures.iter().cloned());
        failures.extend(self.image.failures.iter().cloned());

        MediaStats {
            successful: self.video.successful + self.image.successful,
            skipped: self.video.skipped + self.image.skipped,
            failed: self.video.failed + self.image.failed,
            total_input_size: self.video.total_input_size + self.image.total_input_size,
            total_output_size: self.video.total_output_size + self.image.total_output_size,
            skip_reasons,
            failures,
        }
    }

    /// Serialize a machine-readable JSON report without extra crate dependencies.
    pub fn to_json_report(&self, ctx: &JsonReportContext<'_>) -> String {
        let combined = self.combined();
        let mut out = String::with_capacity(1024);
        out.push_str("{\n");
        out.push_str(&format!("  \"input\": {},\n", json_str(ctx.input)));
        out.push_str(&format!("  \"encoder\": {},\n", json_str(ctx.encoder)));
        out.push_str(&format!("  \"dry_run\": {},\n", ctx.dry_run));
        out.push_str(&format!("  \"interrupted\": {},\n", ctx.interrupted));
        out.push_str(&format!(
            "  \"elapsed_seconds\": {:.3},\n",
            ctx.elapsed.as_secs_f64()
        ));
        if ctx.dry_run {
            out.push_str(&format!(
                "  \"discovered\": {{\"videos\": {}, \"images\": {}}},\n",
                ctx.discovered_videos, ctx.discovered_images
            ));
        }
        out.push_str("  \"video\": ");
        write_media_stats_json(&mut out, &self.video, "  ");
        out.push_str(",\n  \"image\": ");
        write_media_stats_json(&mut out, &self.image, "  ");
        out.push_str(",\n  \"total\": ");
        write_media_stats_json(&mut out, &combined, "  ");
        out.push_str(",\n  \"failures\": [");
        if !combined.failures.is_empty() {
            out.push('\n');
            for (idx, fail) in combined.failures.iter().enumerate() {
                let comma = if idx + 1 < combined.failures.len() {
                    ","
                } else {
                    ""
                };
                out.push_str(&format!(
                    "    {{\"type\": {}, \"path\": {}, \"error\": {}}}{}\n",
                    json_str(fail.media_type),
                    json_str(&fail.path.to_string_lossy()),
                    json_str(&fail.error),
                    comma
                ));
            }
            out.push_str("  ");
        }
        out.push_str("]\n}\n");
        out
    }
}

/// Metadata accompanying a JSON run summary.
pub struct JsonReportContext<'a> {
    pub input: &'a str,
    pub encoder: &'a str,
    pub dry_run: bool,
    pub interrupted: bool,
    pub elapsed: Duration,
    pub discovered_videos: usize,
    pub discovered_images: usize,
}

fn write_media_stats_json(out: &mut String, stats: &MediaStats, indent: &str) {
    out.push_str("{\n");
    out.push_str(&format!("{}  \"successful\": {},\n", indent, stats.successful));
    out.push_str(&format!("{}  \"skipped\": {},\n", indent, stats.skipped));
    out.push_str(&format!("{}  \"failed\": {},\n", indent, stats.failed));
    out.push_str(&format!(
        "{}  \"total_input_bytes\": {},\n",
        indent, stats.total_input_size
    ));
    out.push_str(&format!(
        "{}  \"total_output_bytes\": {},\n",
        indent, stats.total_output_size
    ));
    out.push_str(&format!(
        "{}  \"saved_bytes\": {},\n",
        indent,
        stats.saved_bytes()
    ));
    out.push_str(&format!(
        "{}  \"savings_percent\": {:.2},\n",
        indent,
        stats.savings_percent()
    ));
    out.push_str(&format!("{}  \"skip_reasons\": {{", indent));
    let items = stats.sorted_skip_reasons();
    for (idx, (reason, count)) in items.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!("{}: {}", json_str(reason), count));
    }
    out.push_str("}\n");
    out.push_str(&format!("{}}}", indent));
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[inline]
pub fn savings_percent(input_size: u64, output_size: u64) -> f64 {
    if input_size == 0 {
        0.0
    } else {
        (1.0 - output_size as f64 / input_size as f64) * 100.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_skip_reasons_covers_all_common_cases() {
        assert_eq!(classify_skip_reason("已是H.265编码 (缓存)"), "缓存命中");
        assert_eq!(classify_skip_reason("已是H.265编码"), "已是现代编码");
        assert_eq!(classify_skip_reason("已是AV1编码"), "已是现代编码");
        assert_eq!(
            classify_skip_reason("源H.264码率已极低 (BPP=0.0200 < 0.032)"),
            "源码率已极低"
        );
        assert_eq!(
            classify_skip_reason("编码中体积已达 10 MB，已提前熔断保留原文件"),
            "编码期熔断"
        );
        assert_eq!(
            classify_skip_reason("视觉无损下预估节省 8.0% < 最低要求 15%"),
            "预估省空间不足"
        );
        assert_eq!(classify_skip_reason("收益过小 (2.1% < 5%)"), "实际节省不足");
        assert_eq!(classify_skip_reason("WebP更大 (2 MB >= 1 MB)"), "输出未变小");
    }

    #[test]
    fn json_report_escapes_strings_and_aggregates_totals() {
        let mut stats = ConversionStats::default();
        stats
            .video
            .record_converted(&FileStats::new(1000, 400, Duration::from_secs(2)));
        stats.video.record_skipped_reason("已是H.265编码");
        stats.image.record_failed_detail(
            "image",
            PathBuf::from("/tmp/bad\"img\\1.jpg"),
            "decode\nfailed".to_string(),
        );

        let json = stats.to_json_report(&JsonReportContext {
            input: "/tmp/in",
            encoder: "cpu",
            dry_run: false,
            interrupted: false,
            elapsed: Duration::from_millis(2500),
            discovered_videos: 2,
            discovered_images: 1,
        });

        assert!(json.contains("\"saved_bytes\": 600"));
        assert!(json.contains("\"savings_percent\": 60.00"));
        assert!(json.contains("\"已是现代编码\": 1"));
        assert!(json.contains("/tmp/bad\\\"img\\\\1.jpg"));
        assert!(json.contains("decode\\nfailed"));
    }
}
