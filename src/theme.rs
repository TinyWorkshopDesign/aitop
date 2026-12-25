//! Color themes, each with a single tint. Yellow and red are the same in all of them, and mean a problem.

use objc2_foundation::{NSString, NSUserDefaults, ns_string};
use ratatui::style::Color;
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct Theme {
    pub name: &'static str,
    /// Bars, charts and states when all is well.
    pub tint: Color,
    /// Segments of the memory bar.
    pub memory: [Color; 5],
    pub memory_rest: Color,
}

const fn theme(name: &'static str, tint: Color, memory: [u8; 5], rest: u8) -> Theme {
    let [a, b, c, d, e] = memory;
    Theme {
        name,
        tint,
        memory: [Color::Indexed(a), Color::Indexed(b), Color::Indexed(c), Color::Indexed(d), Color::Indexed(e)],
        memory_rest: Color::Indexed(rest),
    }
}

/// Fixed shades: the terminal's own blue is often too dark to read. The first theme is the default.
pub const THEMES: [Theme; 4] = [
    theme("steel", Color::Indexed(67), [110, 31, 67, 24, 153], 242),
    theme("green", Color::Indexed(71), [114, 29, 71, 22, 157], 242),
    theme("amber", Color::Indexed(172), [179, 130, 172, 94, 223], 242),
    theme("mono", Color::Reset, [252, 243, 248, 240, 255], 237),
];

static CURRENT: AtomicUsize = AtomicUsize::new(0);

pub fn current() -> &'static Theme {
    &THEMES[CURRENT.load(Ordering::Relaxed) % THEMES.len()]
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
    fn themes_are_found_by_name() {
        assert!(select("Amber") && current().name == "amber");
        assert!(!select("nope") && current().name == "amber");
        assert!(select(THEMES[0].name));
        for (i, t) in THEMES.iter().enumerate() {
            assert!(THEMES[i + 1..].iter().all(|o| o.name != t.name));
            assert!(!t.memory.contains(&t.memory_rest));
        }
    }
}
