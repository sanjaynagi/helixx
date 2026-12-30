//! Smooth, zero-overhead terminal progress bars & spinners (braille + line + keep `✓`).
//!
//! When the `progress` feature is disabled, every type and method compiles to a zero-cost no-op.
//! When enabled, a single shared background ticker thread wakes only while tasks are active,
//! waits for the configurable grace delay (default 150 ms) so fast calls never flicker, and
//! renders sleek `indicatif` progress bars/spinners on `stderr` (or forwards to a notebook sink).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Enable automatically when `stderr` is a TTY (or a notebook sink is attached).
    Auto = 0,
    /// Always render progress even if `stderr` is not a TTY.
    Always = 1,
    /// Disable all progress output (zero overhead).
    Never = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub mode: Mode,
    pub delay_ms: u64,
    pub keep: bool,
}

#[cfg(feature = "progress")]
mod imp {
    use super::{Config, Mode};
    use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle, TermLike};
    use std::io::{IsTerminal, Write};
    use std::sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering},
    };
    use std::time::{Duration, Instant};

    /// Minimal `TermLike` target that writes ANSI progress lines directly to `stderr` even
    /// when `stderr` is not a TTY (used only when the user explicitly selects `Mode::Always`).
    #[derive(Debug)]
    struct ForceStderr;

    impl TermLike for ForceStderr {
        fn move_cursor_up(&self, n: usize) -> std::io::Result<()> {
            if n > 0 {
                write!(std::io::stderr(), "\x1b[{n}A")?;
            }
            Ok(())
        }
        fn move_cursor_down(&self, n: usize) -> std::io::Result<()> {
            if n > 0 {
                write!(std::io::stderr(), "\x1b[{n}B")?;
            }
            Ok(())
        }
        fn move_cursor_right(&self, n: usize) -> std::io::Result<()> {
            if n > 0 {
                write!(std::io::stderr(), "\x1b[{n}C")?;
            }
            Ok(())
        }
        fn move_cursor_left(&self, n: usize) -> std::io::Result<()> {
            if n > 0 {
                write!(std::io::stderr(), "\x1b[{n}D")?;
            }
            Ok(())
        }
        fn write_line(&self, s: &str) -> std::io::Result<()> {
            let mut err = std::io::stderr().lock();
            writeln!(err, "\r{s}\x1b[K")?;
            err.flush()
        }
        fn write_str(&self, s: &str) -> std::io::Result<()> {
            let mut err = std::io::stderr().lock();
            write!(err, "{s}")?;
            err.flush()
        }
        fn clear_line(&self) -> std::io::Result<()> {
            let mut err = std::io::stderr().lock();
            write!(err, "\r\x1b[K")?;
            err.flush()
        }
        fn flush(&self) -> std::io::Result<()> {
            std::io::stderr().flush()
        }
        fn width(&self) -> u16 {
            100
        }
    }

    const BRAILLE: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", "✓"];
    const BAR_CHARS: &str = "━╸─";
    const TICK_MS: u64 = 80;

    static MODE_INIT: OnceLock<()> = OnceLock::new();
    static MODE: AtomicU8 = AtomicU8::new(Mode::Auto as u8);
    static DELAY_MS: AtomicU64 = AtomicU64::new(150);
    static KEEP: AtomicBool = AtomicBool::new(true);

    fn init_from_env() {
        MODE_INIT.get_or_init(|| {
            if let Ok(val) = std::env::var("HELIXX_PROGRESS") {
                match val.trim().to_ascii_lowercase().as_str() {
                    "0" | "false" | "no" | "off" | "never" => {
                        MODE.store(Mode::Never as u8, Ordering::Relaxed);
                    }
                    "1" | "true" | "yes" | "on" | "always" => {
                        MODE.store(Mode::Always as u8, Ordering::Relaxed);
                    }
                    "auto" => {
                        MODE.store(Mode::Auto as u8, Ordering::Relaxed);
                    }
                    _ => {}
                }
            }
        });
    }

    pub fn set_config(cfg: Config) {
        init_from_env();
        MODE.store(cfg.mode as u8, Ordering::Relaxed);
        DELAY_MS.store(cfg.delay_ms, Ordering::Relaxed);
        KEEP.store(cfg.keep, Ordering::Relaxed);
    }

    pub fn get_config() -> Config {
        init_from_env();
        let mode = match MODE.load(Ordering::Relaxed) {
            1 => Mode::Always,
            2 => Mode::Never,
            _ => Mode::Auto,
        };
        Config {
            mode,
            delay_ms: DELAY_MS.load(Ordering::Relaxed),
            keep: KEEP.load(Ordering::Relaxed),
        }
    }

    /// Snapshot of an active task exposed to external (e.g. Marimo/Jupyter) polling bridges.
    #[derive(Debug, Clone)]
    pub struct Snapshot {
        pub label: String,
        pub unit: &'static str,
        pub pos: u64,
        pub total: Option<u64>,
        pub elapsed_secs: f64,
        pub done: bool,
    }

    /// Shared handle polled by notebook bridges (Marimo / Jupyter) on the calling Python thread.
    pub struct CaptureHandle {
        inner: Mutex<Option<Arc<TaskState>>>,
    }

    impl CaptureHandle {
        pub fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: Mutex::new(None),
            })
        }

        pub fn snapshot(&self) -> Option<Snapshot> {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let st = guard.as_ref()?;
            let total = st.total.load(Ordering::Relaxed);
            Some(Snapshot {
                label: st.label.clone(),
                unit: st.unit,
                pos: st.pos.load(Ordering::Relaxed),
                total: if total == u64::MAX { None } else { Some(total) },
                elapsed_secs: st.started.elapsed().as_secs_f64(),
                done: st.done.load(Ordering::Acquire),
            })
        }
    }

    thread_local! {
        static CAPTURE: std::cell::RefCell<Vec<Arc<CaptureHandle>>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// RAII guard that routes Rust progress tasks created on the current thread into a
    /// `CaptureHandle` instead of `stderr`. Thread-local storage ensures overlapping
    /// notebook/Dask operations never route into each other's handles.
    pub struct CaptureGuard {
        _private: (),
    }

    impl CaptureGuard {
        pub fn install(handle: Arc<CaptureHandle>) -> Self {
            CAPTURE.with(|stack| stack.borrow_mut().push(handle));
            Self { _private: () }
        }
    }

    impl Drop for CaptureGuard {
        fn drop(&mut self) {
            CAPTURE.with(|stack| {
                stack.borrow_mut().pop();
            });
        }
    }

    pub(super) fn active_capture() -> Option<Arc<CaptureHandle>> {
        CAPTURE.with(|stack| stack.borrow().last().cloned())
    }

    #[inline]
    fn should_render_terminal() -> bool {
        init_from_env();
        match MODE.load(Ordering::Relaxed) {
            1 => true,
            2 => false,
            _ => std::io::stderr().is_terminal(),
        }
    }

    struct TaskState {
        label: String,
        unit: &'static str,
        pos: AtomicU64,
        /// `u64::MAX` encodes indeterminate spinner; otherwise determinate length.
        total: AtomicU64,
        done: AtomicBool,
        started: Instant,
        delay: Duration,
        keep: bool,
        force_stderr: bool,
        pb: Mutex<Option<ProgressBar>>,
    }

    impl TaskState {
        fn fmt_count(n: u64) -> String {
            let s = n.to_string();
            let bytes = s.as_bytes();
            let mut out = String::with_capacity(s.len() + s.len() / 3);
            for (i, &b) in bytes.iter().enumerate() {
                if i > 0 && (bytes.len() - i).is_multiple_of(3) {
                    out.push(',');
                }
                out.push(b as char);
            }
            out
        }

        fn fmt_duration(secs: f64) -> String {
            if secs < 60.0 {
                format!("{secs:.1}s")
            } else {
                let m = (secs / 60.0).floor() as u64;
                let s = secs - (m as f64) * 60.0;
                format!("{m}m{s:04.1}s")
            }
        }

        fn ensure_bar_and_tick(&self) {
            if self.done.load(Ordering::Acquire) {
                return;
            }
            if self.started.elapsed() < self.delay {
                return;
            }
            let mut guard = self.pb.lock().unwrap_or_else(|e| e.into_inner());
            if self.done.load(Ordering::Acquire) {
                return;
            }
            let total_raw = self.total.load(Ordering::Relaxed);
            let pos = self.pos.load(Ordering::Relaxed);
            let is_new = guard.is_none();
            let pb = guard.get_or_insert_with(|| {
                let pb = ProgressBar::hidden();
                if total_raw == u64::MAX {
                    pb.set_style(
                        ProgressStyle::with_template("{spinner:.cyan.bold} {prefix:26.bold} {msg}")
                            .unwrap_or_else(|_| ProgressStyle::default_spinner())
                            .tick_strings(BRAILLE),
                    );
                } else {
                    pb.set_length(total_raw.max(1));
                    pb.set_style(
                        ProgressStyle::with_template(
                            "{spinner:.cyan.bold} {prefix:26.bold} {bar:24.cyan/238} {msg}",
                        )
                        .unwrap_or_else(|_| ProgressStyle::default_bar())
                        .progress_chars(BAR_CHARS)
                        .tick_strings(BRAILLE),
                    );
                }
                pb.set_prefix(self.label.clone());
                pb
            });

            let elapsed = self.started.elapsed().as_secs_f64();
            if total_raw == u64::MAX {
                if pos > 0 {
                    let rate = if elapsed > 0.05 {
                        format!(" ({}/s)", Self::fmt_count((pos as f64 / elapsed) as u64))
                    } else {
                        String::new()
                    };
                    pb.set_message(format!(
                        "{} {} · {}{}",
                        Self::fmt_count(pos),
                        self.unit,
                        Self::fmt_duration(elapsed),
                        rate
                    ));
                } else {
                    pb.set_message(Self::fmt_duration(elapsed));
                }
            } else {
                let total = total_raw.max(1);
                if pb.length() != Some(total) {
                    pb.set_length(total);
                }
                let clamped = pos.min(total);
                pb.set_position(clamped);
                let pct = ((clamped as f64 / total as f64) * 100.0).round() as u64;
                let eta = if clamped > 0 && clamped < total && elapsed > 0.05 {
                    let rem = elapsed * ((total - clamped) as f64 / clamped as f64);
                    format!("  eta {}", Self::fmt_duration(rem))
                } else {
                    String::new()
                };
                if total <= 10_000 {
                    pb.set_message(format!(
                        "{:>5}/{:<5} {} · {}{}",
                        clamped,
                        total,
                        self.unit,
                        Self::fmt_duration(elapsed),
                        eta
                    ));
                } else {
                    pb.set_message(format!(
                        "{:>3}%  {} {} · {}{}",
                        pct,
                        Self::fmt_count(clamped),
                        self.unit,
                        Self::fmt_duration(elapsed),
                        eta
                    ));
                }
            }
            if is_new {
                let target = if self.force_stderr && !std::io::stderr().is_terminal() {
                    ProgressDrawTarget::term_like_with_hz(Box::new(ForceStderr), 15)
                } else {
                    ProgressDrawTarget::stderr_with_hz(15)
                };
                pb.set_draw_target(target);
            }
            pb.tick();
        }

        fn finish_terminal(&self) {
            self.done.store(true, Ordering::Release);
            let mut guard = self.pb.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pb) = guard.take() else {
                return;
            };
            if !self.keep {
                pb.finish_and_clear();
                return;
            }
            let elapsed = self.started.elapsed().as_secs_f64();
            let total_raw = self.total.load(Ordering::Relaxed);
            let pos = self.pos.load(Ordering::Relaxed);
            if total_raw == u64::MAX {
                pb.set_style(
                    ProgressStyle::with_template("{spinner:.green.bold} {prefix:26.bold} {msg}")
                        .unwrap_or_else(|_| ProgressStyle::default_spinner())
                        .tick_strings(BRAILLE),
                );
                let msg = if pos > 0 {
                    let rate = if elapsed > 0.01 {
                        format!(" ({}/s)", Self::fmt_count((pos as f64 / elapsed) as u64))
                    } else {
                        String::new()
                    };
                    format!(
                        "{} {} · {}{}",
                        Self::fmt_count(pos),
                        self.unit,
                        Self::fmt_duration(elapsed),
                        rate
                    )
                } else {
                    Self::fmt_duration(elapsed)
                };
                pb.finish_with_message(msg);
            } else {
                let total = total_raw.max(1);
                pb.set_style(
                    ProgressStyle::with_template(
                        "{spinner:.green.bold} {prefix:26.bold} {bar:24.cyan/238} {msg}",
                    )
                    .unwrap_or_else(|_| ProgressStyle::default_bar())
                    .progress_chars(BAR_CHARS)
                    .tick_strings(BRAILLE),
                );
                pb.set_length(total);
                pb.set_position(total);
                let msg = if total <= 10_000 {
                    format!(
                        "{:>5}/{:<5} {} · {}",
                        total,
                        total,
                        self.unit,
                        Self::fmt_duration(elapsed)
                    )
                } else {
                    format!(
                        "100%  {} {} · {}",
                        Self::fmt_count(total),
                        self.unit,
                        Self::fmt_duration(elapsed)
                    )
                };
                pb.finish_with_message(msg);
            }
            eprintln!();
        }
    }

    struct Ticker {
        tasks: Mutex<Vec<Arc<TaskState>>>,
        cv: Condvar,
    }

    fn ticker() -> &'static Arc<Ticker> {
        static TICKER: OnceLock<Arc<Ticker>> = OnceLock::new();
        TICKER.get_or_init(|| {
            let t = Arc::new(Ticker {
                tasks: Mutex::new(Vec::new()),
                cv: Condvar::new(),
            });
            let bg = Arc::clone(&t);
            let _ = std::thread::Builder::new()
                .name("helixx-progress".into())
                .spawn(move || {
                    let mut guard = bg.tasks.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        while guard.is_empty() {
                            guard = bg.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        let snapshot: Vec<Arc<TaskState>> = guard.clone();
                        drop(guard);
                        for st in &snapshot {
                            st.ensure_bar_and_tick();
                        }
                        guard = bg.tasks.lock().unwrap_or_else(|e| e.into_inner());
                        guard.retain(|st| !st.done.load(Ordering::Acquire));
                        if !guard.is_empty() {
                            let (g, _) = bg
                                .cv
                                .wait_timeout(guard, Duration::from_millis(TICK_MS))
                                .unwrap_or_else(|e| e.into_inner());
                            guard = g;
                        }
                    }
                });
            t
        })
    }

    /// RAII progress handle for either a determinate bar or an indeterminate spinner.
    pub struct Task {
        state: Option<Arc<TaskState>>,
        captured: bool,
    }

    impl Task {
        /// Start a determinate progress bar with a known `total`.
        pub fn bar(total: u64, label: impl Into<String>, unit: &'static str) -> Self {
            Self::start(Some(total.max(1)), label, unit)
        }

        /// Start an indeterminate spinner (optionally counting `unit` via `.inc(...)`).
        pub fn spinner(label: impl Into<String>, unit: &'static str) -> Self {
            Self::start(None, label, unit)
        }

        fn start(total: Option<u64>, label: impl Into<String>, unit: &'static str) -> Self {
            let cfg = get_config();
            if cfg.mode == Mode::Never {
                return Self {
                    state: None,
                    captured: false,
                };
            }
            if let Some(cap) = active_capture() {
                let mut guard = cap.inner.lock().unwrap_or_else(|e| e.into_inner());
                // Only attach if no inner task is already captured (or replace finished one).
                if guard
                    .as_ref()
                    .is_none_or(|st| st.done.load(Ordering::Acquire))
                {
                    let st = Arc::new(TaskState {
                        label: label.into(),
                        unit,
                        pos: AtomicU64::new(0),
                        total: AtomicU64::new(total.unwrap_or(u64::MAX)),
                        done: AtomicBool::new(false),
                        started: Instant::now(),
                        delay: Duration::from_millis(cfg.delay_ms),
                        keep: cfg.keep,
                        force_stderr: false,
                        pb: Mutex::new(None),
                    });
                    *guard = Some(Arc::clone(&st));
                    return Self {
                        state: Some(st),
                        captured: true,
                    };
                }
                return Self {
                    state: None,
                    captured: false,
                };
            }
            if !should_render_terminal() {
                return Self {
                    state: None,
                    captured: false,
                };
            }
            let st = Arc::new(TaskState {
                label: label.into(),
                unit,
                pos: AtomicU64::new(0),
                total: AtomicU64::new(total.unwrap_or(u64::MAX)),
                done: AtomicBool::new(false),
                started: Instant::now(),
                delay: Duration::from_millis(cfg.delay_ms),
                keep: cfg.keep,
                force_stderr: cfg.mode == Mode::Always,
                pb: Mutex::new(None),
            });
            let t = ticker();
            {
                let mut guard = t.tasks.lock().unwrap_or_else(|e| e.into_inner());
                guard.push(Arc::clone(&st));
            }
            t.cv.notify_one();
            Self {
                state: Some(st),
                captured: false,
            }
        }

        #[inline]
        pub fn inc(&self, delta: u64) {
            if let Some(st) = &self.state {
                st.pos.fetch_add(delta, Ordering::Relaxed);
            }
        }

        #[inline]
        pub fn set_position(&self, pos: u64) {
            if let Some(st) = &self.state {
                st.pos.store(pos, Ordering::Relaxed);
            }
        }

        #[inline]
        pub fn set_length(&self, total: u64) {
            if let Some(st) = &self.state {
                st.total.store(total.max(1), Ordering::Relaxed);
            }
        }

        pub fn finish(mut self) {
            self.finish_inner();
        }

        fn finish_inner(&mut self) {
            if let Some(st) = self.state.take() {
                if self.captured {
                    st.done.store(true, Ordering::Release);
                } else {
                    st.finish_terminal();
                    let t = ticker();
                    let mut guard = t.tasks.lock().unwrap_or_else(|e| e.into_inner());
                    guard.retain(|x| !Arc::ptr_eq(x, &st));
                }
            }
        }
    }

    impl Drop for Task {
        fn drop(&mut self) {
            self.finish_inner();
        }
    }
}

#[cfg(not(feature = "progress"))]
mod imp {
    use super::{Config, Mode};

    pub fn set_config(_cfg: Config) {}

    pub fn get_config() -> Config {
        Config {
            mode: Mode::Never,
            delay_ms: 150,
            keep: true,
        }
    }

    pub struct Task;

    impl Task {
        #[inline]
        pub fn bar(_total: u64, _label: impl Into<String>, _unit: &'static str) -> Self {
            Self
        }

        #[inline]
        pub fn spinner(_label: impl Into<String>, _unit: &'static str) -> Self {
            Self
        }

        #[inline]
        pub fn inc(&self, _delta: u64) {}

        #[inline]
        pub fn set_position(&self, _pos: u64) {}

        #[inline]
        pub fn set_length(&self, _total: u64) {}

        #[inline]
        pub fn finish(self) {}
    }
}

pub use imp::{Task, get_config, set_config};

#[cfg(feature = "progress")]
pub use imp::{CaptureGuard, CaptureHandle, Snapshot};

#[cfg(all(test, feature = "progress"))]
mod tests {
    use super::*;

    #[test]
    fn capture_guards_are_thread_local_and_nested() {
        let h1 = CaptureHandle::new();
        let h2 = CaptureHandle::new();
        let g1 = CaptureGuard::install(std::sync::Arc::clone(&h1));
        let g2 = CaptureGuard::install(std::sync::Arc::clone(&h2));
        let other = std::thread::spawn(|| {
            assert!(imp::active_capture().is_none());
            let ht = CaptureHandle::new();
            let _gt = CaptureGuard::install(std::sync::Arc::clone(&ht));
            let active = imp::active_capture().expect("thread handle should be active");
            assert!(std::sync::Arc::ptr_eq(&active, &ht));
        });
        other.join().unwrap();
        let active = imp::active_capture().expect("g2 should remain active");
        assert!(std::sync::Arc::ptr_eq(&active, &h2));
        drop(g2);
        let active = imp::active_capture().expect("g1 should remain active");
        assert!(std::sync::Arc::ptr_eq(&active, &h1));
        drop(g1);
        assert!(imp::active_capture().is_none());
    }
}
