//! Zero-dependency PowerShell / Terminal UI helpers (`v0.10.1`):
//! - Automatically enables Windows Console **VT100 / ANSI TrueColor** (`ENABLE_VIRTUAL_TERMINAL_PROCESSING`)
//!   and **UTF-8 (`CP_UTF8 = 65001`)** via `kernel32.dll` FFI so Windows PowerShell 5.1, PowerShell 7,
//!   and Windows Terminal render crisp Unicode rounded boxes and colors with `0` external crates.
//! - Respects `NO_COLOR`, `FORCE_COLOR`, and `std::io::IsTerminal` (clean plain output when piped!).

use std::env;
use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

static COLOR_ENABLED: AtomicBool = AtomicBool::new(false);
static UNICODE_ENABLED: AtomicBool = AtomicBool::new(true);
static TERM_WIDTH: AtomicUsize = AtomicUsize::new(92);

#[cfg(windows)]
mod win_console {
    pub const STD_OUTPUT_HANDLE: i32 = -11;
    pub const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
    pub const CP_UTF8: u32 = 65001;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct Coord {
        pub x: i16,
        pub y: i16,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct SmallRect {
        pub left: i16,
        pub top: i16,
        pub right: i16,
        pub bottom: i16,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct ConsoleScreenBufferInfo {
        pub dw_size: Coord,
        pub dw_cursor_position: Coord,
        pub w_attributes: u16,
        pub sr_window: SmallRect,
        pub dw_maximum_window_size: Coord,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetStdHandle(n_std_handle: i32) -> isize;
        pub fn GetConsoleMode(h_console_handle: isize, lp_mode: *mut u32) -> i32;
        pub fn SetConsoleMode(h_console_handle: isize, dw_mode: u32) -> i32;
        pub fn SetConsoleOutputCP(w_code_page_id: u32) -> i32;
        pub fn SetConsoleCP(w_code_page_id: u32) -> i32;
        pub fn GetConsoleScreenBufferInfo(
            h_console_output: isize,
            lp_console_screen_buffer_info: *mut ConsoleScreenBufferInfo,
        ) -> i32;
    }

    pub fn init_windows_console() -> (bool, Option<usize>) {
        unsafe {
            let _ = SetConsoleOutputCP(CP_UTF8);
            let _ = SetConsoleCP(CP_UTF8);
            let h = GetStdHandle(STD_OUTPUT_HANDLE);
            if h == 0 || h == -1 {
                return (false, None);
            }
            let mut mode: u32 = 0;
            let mut vt_ok = false;
            if GetConsoleMode(h, &mut mode) != 0 {
                if (mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
                    || SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
                {
                    vt_ok = true;
                }
            }
            let mut info = ConsoleScreenBufferInfo::default();
            let width = if GetConsoleScreenBufferInfo(h, &mut info) != 0 {
                let w = (info.sr_window.right - info.sr_window.left + 1) as isize;
                if w > 20 { Some(w as usize) } else { None }
            } else {
                None
            };
            (vt_ok, width)
        }
    }
}

/// Initialize console VT100 colors, UTF-8 code page, and dynamic terminal width.
pub fn init() {
    let no_color = env::var_os("NO_COLOR").is_some();
    let force_color = env::var_os("FORCE_COLOR").is_some()
        || env::var_os("CLICOLOR_FORCE").is_some();
    let is_tty = io::stdout().is_terminal();

    #[cfg(windows)]
    let (vt_ok, detected_w) = win_console::init_windows_console();
    #[cfg(not(windows))]
    let (vt_ok, detected_w): (bool, Option<usize>) = (true, None);

    let env_w = env::var("COLUMNS").ok().and_then(|s| s.parse::<usize>().ok());
    let width = detected_w.or(env_w).unwrap_or(104).clamp(68, 124);
    TERM_WIDTH.store(width, Ordering::Relaxed);

    let enable_color = !no_color && (force_color || (is_tty && vt_ok));
    COLOR_ENABLED.store(enable_color, Ordering::Relaxed);
    UNICODE_ENABLED.store(true, Ordering::Relaxed);
}

#[inline]
pub fn colors_on() -> bool {
    COLOR_ENABLED.load(Ordering::Relaxed)
}

#[inline]
pub fn width() -> usize {
    TERM_WIDTH.load(Ordering::Relaxed)
}

#[inline]
pub fn is_tty() -> bool {
    io::stdout().is_terminal()
}

fn wrap(code: &str, s: &str) -> String {
    if colors_on() {
        format!("\x1b[{code}m{s}\x1b[0m")
    } else {
        s.to_string()
    }
}

pub fn bold(s: &str) -> String { wrap("1", s) }
pub fn dim(s: &str) -> String { wrap("2;37", s) }
pub fn cyan(s: &str) -> String { wrap("38;5;39", s) }
pub fn bold_cyan(s: &str) -> String { wrap("1;38;5;39", s) }
pub fn emerald(s: &str) -> String { wrap("38;5;48", s) }
pub fn bold_emerald(s: &str) -> String { wrap("1;38;5;48", s) }
pub fn amber(s: &str) -> String { wrap("38;5;214", s) }
pub fn bold_amber(s: &str) -> String { wrap("1;38;5;214", s) }
pub fn rose(s: &str) -> String { wrap("38;5;204", s) }
pub fn bold_rose(s: &str) -> String { wrap("1;38;5;204", s) }
pub fn violet(s: &str) -> String { wrap("38;5;141", s) }
pub fn bold_violet(s: &str) -> String { wrap("1;38;5;141", s) }

pub fn badge_ok(s: &str) -> String {
    if colors_on() {
        format!("\x1b[1;38;5;16;48;5;48m {s} \x1b[0m")
    } else {
        format!("[{s}]")
    }
}

pub fn badge_warn(s: &str) -> String {
    if colors_on() {
        format!("\x1b[1;38;5;16;48;5;214m {s} \x1b[0m")
    } else {
        format!("[{s}]")
    }
}

pub fn badge_err(s: &str) -> String {
    if colors_on() {
        format!("\x1b[1;38;5;15;48;5;197m {s} \x1b[0m")
    } else {
        format!("[{s}]")
    }
}

pub fn badge_info(s: &str) -> String {
    if colors_on() {
        format!("\x1b[1;38;5;16;48;5;39m {s} \x1b[0m")
    } else {
        format!("[{s}]")
    }
}

/// Compute visible display column width of a string containing ANSI CSI escape sequences.
pub fn visible_len(s: &str) -> usize {
    let mut len = 0usize;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for ch in chars.by_ref() {
                if ('@'..='~').contains(&ch) {
                    break;
                }
            }
            continue;
        }
        len += 1;
    }
    len
}

/// Truncate a plain (non-ANSI) string cleanly to `max_chars` with `…` if needed.
pub fn truncate_plain(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    if max_chars <= 1 {
        return "…".to_string();
    }
    let mut out: String = s.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

/// Print a sleek rounded box card with exact ANSI-aware right-border alignment.
pub fn print_card(title: &str, lines: &[String]) {
    let w = width();
    let inner = w.saturating_sub(4);
    let title_vis = visible_len(title);
    let top_fill = inner.saturating_sub(title_vis + 2);
    let border = |s: &str| dim(s);

    println!(
        "{} {} {}",
        border("╭─"),
        title,
        border(&format!("{}╮", "─".repeat(top_fill + 1)))
    );
    for line in lines {
        let vlen = visible_len(line);
        let pad = inner.saturating_sub(vlen);
        println!("{} {}{} {}", border("│"), line, " ".repeat(pad), border("│"));
    }
    println!("{}", border(&format!("╰{}╯", "─".repeat(inner + 2))));
}

/// Render two rounded cards side-by-side on wide terminals (`width() >= 96`),
/// or cleanly stacked on narrow consoles.
pub fn print_split_cards(
    left_title: &str,
    left_lines: &[String],
    right_title: &str,
    right_lines: &[String],
) {
    let w = width();
    if w < 96 {
        print_card(left_title, left_lines);
        print_card(right_title, right_lines);
        return;
    }
    let gap = 2usize;
    let left_w = (w - gap) * 56 / 100;
    let right_w = w - gap - left_w;
    let l_in = left_w.saturating_sub(4);
    let r_in = right_w.saturating_sub(4);
    let border = |s: &str| dim(s);

    let l_top_fill = l_in.saturating_sub(visible_len(left_title) + 2);
    let r_top_fill = r_in.saturating_sub(visible_len(right_title) + 2);
    println!(
        "{} {} {}{}{} {} {}",
        border("╭─"),
        left_title,
        border(&format!("{}╮", "─".repeat(l_top_fill + 1))),
        " ".repeat(gap),
        border("╭─"),
        right_title,
        border(&format!("{}╮", "─".repeat(r_top_fill + 1))),
    );

    let rows = left_lines.len().max(right_lines.len());
    for i in 0..rows {
        let ll = left_lines.get(i).map(|s| s.as_str()).unwrap_or("");
        let rl = right_lines.get(i).map(|s| s.as_str()).unwrap_or("");
        let lpad = l_in.saturating_sub(visible_len(ll));
        let rpad = r_in.saturating_sub(visible_len(rl));
        println!(
            "{} {}{} {}{}{} {}{} {}",
            border("│"),
            ll,
            " ".repeat(lpad),
            border("│"),
            " ".repeat(gap),
            border("│"),
            rl,
            " ".repeat(rpad),
            border("│"),
        );
    }

    println!(
        "{}{}{}",
        border(&format!("╰{}╯", "─".repeat(l_in + 2))),
        " ".repeat(gap),
        border(&format!("╰{}╯", "─".repeat(r_in + 2))),
    );
}

/// Print a section divider `─── Label ─────────`.
pub fn print_divider(label: &str) {
    let w = width();
    let lv = visible_len(label);
    let right = w.saturating_sub(lv + 6);
    println!("{} {} {}", dim("───"), bold(label), dim(&"─".repeat(right)));
}

/// Render a crisp Unicode block bar (`0.0..=1.0`) of `bar_width` cells.
pub fn bar_meter(frac: f64, bar_width: usize) -> String {
    let f = frac.clamp(0.0, 1.0);
    let filled = (f * bar_width as f64).round() as usize;
    let empty = bar_width.saturating_sub(filled);
    format!("{}{}", cyan(&"█".repeat(filled)), dim(&"░".repeat(empty)))
}

/// Draw a live single-line inline progress bar on interactive TTYs.
pub fn print_inline_progress(label: &str, cur: usize, total: usize) {
    if !is_tty() {
        return;
    }
    let frac = if total > 0 { cur as f64 / total as f64 } else { 1.0 };
    let pct = (frac * 100.0).min(100.0);
    print!(
        "\r  {} {} {:>5.1}% ({}/{})   ",
        dim(label),
        bar_meter(frac, 24),
        pct,
        cur,
        total
    );
    let _ = io::stdout().flush();
    if cur >= total {
        println!();
    }
}

/// Clear screen on interactive terminals.
pub fn clear_screen() {
    if is_tty() && colors_on() {
        print!("\x1b[2J\x1b[H");
        let _ = io::stdout().flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_len_strips_ansi_sequences_accurately() {
        assert_eq!(visible_len("plain text"), 10);
        assert_eq!(visible_len("\x1b[1;38;5;39mbitnet-tryte\x1b[0m"), 12);
        assert_eq!(visible_len("\x1b[38;5;48mOK\x1b[0m · \x1b[2;37mdim\x1b[0m"), 8);
        assert_eq!(truncate_plain("abcdefgh", 5), "abcd…");
        assert_eq!(truncate_plain("abc", 5), "abc");
    }
}
