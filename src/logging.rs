use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// Runtime log verbosity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum LogLevel {
    Quiet = 0,
    Info = 1,
    Debug = 2,
}

impl LogLevel {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.to_lowercase().as_str() {
            "quiet" | "error" => Ok(Self::Quiet),
            "info" => Ok(Self::Info),
            "debug" | "verbose" => Ok(Self::Debug),
            _ => anyhow::bail!("无效的日志级别: {} (可选: quiet, info, debug)", s),
        }
    }
}

/// Terminal ANSI color policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    Auto,
    Always,
    Never,
}

impl ColorMode {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.to_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "always" => Ok(Self::Always),
            "never" => Ok(Self::Never),
            _ => anyhow::bail!("无效的颜色模式: {} (可选: auto, always, never)", s),
        }
    }

    /// Resolve whether ANSI colors should be emitted on stdout.
    pub fn should_color_stdout(self) -> bool {
        match self {
            Self::Always => true,
            Self::Never => false,
            Self::Auto => {
                if std::env::var_os("NO_COLOR").is_some() {
                    return false;
                }
                if std::env::var("CLICOLOR_FORCE").is_ok_and(|v| v != "0" && !v.is_empty()) {
                    return true;
                }
                std::io::stdout().is_terminal()
            }
        }
    }
}

static CURRENT_LEVEL: AtomicU8 = AtomicU8::new(LogLevel::Info as u8);
static JSON_MODE: AtomicBool = AtomicBool::new(false);

pub fn set_log_level(level: LogLevel) {
    CURRENT_LEVEL.store(level as u8, Ordering::Relaxed);
}

pub fn set_json_mode(enabled: bool) {
    JSON_MODE.store(enabled, Ordering::Relaxed);
}

#[inline]
pub fn is_json_mode() -> bool {
    JSON_MODE.load(Ordering::Relaxed)
}

#[inline]
pub fn current_level() -> LogLevel {
    match CURRENT_LEVEL.load(Ordering::Relaxed) {
        0 => LogLevel::Quiet,
        2 => LogLevel::Debug,
        _ => LogLevel::Info,
    }
}

/// Thread-safe, dashboard-aware debug output to stdout.
pub fn log_debug(msg: &str) {
    if !is_json_mode() && current_level() >= LogLevel::Debug {
        crate::ui::write_stdout_line(&format!("[DEBUG] {}", msg));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_mode_parses_valid_values_and_rejects_invalid() {
        assert_eq!(ColorMode::parse("auto").unwrap(), ColorMode::Auto);
        assert_eq!(ColorMode::parse("ALWAYS").unwrap(), ColorMode::Always);
        assert_eq!(ColorMode::parse("never").unwrap(), ColorMode::Never);
        assert!(ColorMode::parse("rgb").is_err());
    }
}
