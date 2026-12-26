//! Color themes, each with a single tint. Yellow and red are the same in all of them, and mean a problem.

use objc2_foundation::{NSString, NSUserDefaults, ns_string};
use ratatui::style::Color;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub struct Theme {
    pub name: &'static str,
    dark: Shades,
    light: Shades,
}

pub struct Shades {
    /// Bars, charts and states when all is well.
    pub tint: Color,
    /// Segments of the memory bar: neighbors differ in lightness, not only in hue.
    pub memory: [Color; 5],
    pub memory_rest: Color,
}

const fn shades(tint: Color, memory: [u8; 5], rest: u8) -> Shades {
    let [a, b, c, d, e] = memory;
    Shades {
        tint,
        memory: [Color::Indexed(a), Color::Indexed(b), Color::Indexed(c), Color::Indexed(d), Color::Indexed(e)],
        memory_rest: Color::Indexed(rest),
    }
}

/// Fixed shades: the terminal's own blue is often too dark to read. The first theme is the default.
pub const THEMES: [Theme; 4] = [
    Theme {
        name: "steel",
        dark: shades(Color::Indexed(67), [153, 67, 110, 32, 74], 243),
        light: shades(Color::Indexed(24), [24, 67, 25, 32, 18], 246),
    },
    Theme {
        name: "green",
        dark: shades(Color::Indexed(71), [157, 71, 114, 65, 72], 243),
        light: shades(Color::Indexed(28), [22, 65, 23, 28, 35], 246),
    },
    Theme {
        name: "amber",
        dark: shades(Color::Indexed(172), [223, 172, 215, 130, 208], 243),
        light: shades(Color::Indexed(94), [94, 166, 58, 137, 52], 246),
    },
    Theme {
        name: "mono",
        dark: shades(Color::Reset, [255, 245, 250, 243, 248], 240),
        light: shades(Color::Reset, [236, 244, 240, 245, 241], 248),
    },
];

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static LIGHT: AtomicBool = AtomicBool::new(false);

pub fn current() -> &'static Theme {
    &THEMES[CURRENT.load(Ordering::Relaxed) % THEMES.len()]
}

fn light() -> bool {
    LIGHT.load(Ordering::Relaxed)
}

pub fn colors() -> &'static Shades {
    if light() { &current().light } else { &current().dark }
}

/// Text of lesser importance: at least 4.5:1 against the usual dark and light backgrounds.
pub fn secondary() -> Color {
    Color::Indexed(if light() { 242 } else { 246 })
}

/// The terminal's yellow and red are made for dark backgrounds.
pub fn warn() -> Color {
    if light() { Color::Indexed(130) } else { Color::Yellow }
}

pub fn bad() -> Color {
    if light() { Color::Indexed(160) } else { Color::Red }
}

/// Asks the terminal for its background color. To be called in raw mode, before reading any key.
pub fn detect_background() {
    if let Some(light) = ask_background().as_deref().and_then(is_light) {
        LIGHT.store(light, Ordering::Relaxed);
    }
}

fn ask_background() -> Option<String> {
    let mut tty = std::fs::File::options().read(true).write(true).open("/dev/tty").ok()?;
    // Every terminal answers the second question, so one that ignores the first costs no waiting.
    tty.write_all(b"\x1b]11;?\x1b\\\x1b[c").ok()?;
    let end = Instant::now() + Duration::from_millis(500);
    let mut reply = vec![];
    while !device_attributes(&reply) {
        let left = end.saturating_duration_since(Instant::now()).as_millis() as i32;
        // select, because on macOS poll does not work on /dev/tty.
        let mut wait = libc::timeval { tv_sec: 0, tv_usec: left * 1000 };
        let ready = unsafe {
            let mut set: libc::fd_set = std::mem::zeroed();
            libc::FD_SET(tty.as_raw_fd(), &mut set);
            libc::select(tty.as_raw_fd() + 1, &mut set, std::ptr::null_mut(), std::ptr::null_mut(), &mut wait)
        };
        let mut buf = [0; 256];
        if ready < 1 {
            return None;
        }
        let n = tty.read(&mut buf).ok().filter(|n| *n > 0)?;
        reply.extend_from_slice(&buf[..n]);
    }
    Some(String::from_utf8_lossy(&reply).into_owned())
}

/// The reply to the second question, `ESC [ ? … c`, has arrived.
fn device_attributes(reply: &[u8]) -> bool {
    reply.windows(3).position(|w| w == b"\x1b[?").is_some_and(|i| reply[i..].contains(&b'c'))
}

/// Reads `rgb:RRRR/GGGG/BBBB`; components have one to four hexadecimal digits.
fn is_light(reply: &str) -> Option<bool> {
    let mut rgb = reply.split_once("rgb:")?.1.split('/').map(|c| {
        let hex: String = c.chars().take_while(char::is_ascii_hexdigit).take(4).collect();
        let max = 16f64.powi(hex.len() as i32) - 1.0;
        u32::from_str_radix(&hex, 16).ok().map(|v| f64::from(v) / max)
    });
    let (r, g, b) = (rgb.next()??, rgb.next()??, rgb.next()??);
    Some(0.299 * r + 0.587 * g + 0.114 * b > 0.5)
}

/// False if there is no theme with this name.
pub fn select(name: &str) -> bool {
    let found = THEMES.iter().position(|t| t.name.eq_ignore_ascii_case(name));
    if let Some(i) = found {
        CURRENT.store(i, Ordering::Relaxed);
    }
    found.is_some()
}

pub fn load_saved() {
    if let Some(name) = NSUserDefaults::standardUserDefaults().stringForKey(ns_string!("theme")) {
        select(&name.to_string());
    }
}

/// Switches to the next theme and remembers it.
pub fn next() {
    CURRENT.store((CURRENT.load(Ordering::Relaxed) + 1) % THEMES.len(), Ordering::Relaxed);
    let name = NSString::from_str(current().name);
    unsafe { NSUserDefaults::standardUserDefaults().setObject_forKey(Some(&name), ns_string!("theme")) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_reply_is_understood() {
        assert_eq!(is_light("\x1b]11;rgb:ffff/ffff/ffff\x1b\\\x1b[?62;22c"), Some(true));
        assert_eq!(is_light("\x1b]11;rgb:28/2c/34\x07\x1b[?62c"), Some(false));
        assert_eq!(is_light("\x1b[?1;2c"), None);
        assert!(device_attributes(b"\x1b]11;rgb:cccc/cccc/cccc\x1b\\\x1b[?62;22c"));
        assert!(!device_attributes(b"\x1b]11;rgb:cccc/cccc/cccc\x1b\\\x1b[?62"));
    }

    #[test]
    fn themes_are_found_by_name() {
        assert!(select("Amber") && current().name == "amber");
        assert!(!select("nope") && current().name == "amber");
        assert!(select(THEMES[0].name));
        for (i, t) in THEMES.iter().enumerate() {
            assert!(THEMES[i + 1..].iter().all(|o| o.name != t.name));
            for s in [&t.dark, &t.light] {
                assert!(!s.memory.contains(&s.memory_rest));
            }
        }
    }
}
