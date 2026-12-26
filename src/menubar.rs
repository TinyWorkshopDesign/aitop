//! Menu bar icon: tokens per second while a model writes, details in the menu.

use crate::logs::Phase;
use crate::monitor::{EngineView, Level, Snapshot, duration, thousands};
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSCellImagePosition, NSFont, NSImage, NSMenu, NSMenuItem,
    NSStatusBar, NSStatusItem, NSVariableStatusItemLength, NSWorkspace,
};
use objc2_foundation::{NSString, NSUserDefaults, ns_string};
use std::cell::{Cell, RefCell};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const GIB: f64 = 1_073_741_824.0;
/// Slower than the full screen: the icon stays on all day.
const INTERVAL_MS: u32 = 2000;
const AGENT: &str = "io.github.tinyworkshopdesign.aitop";
/// Runs the icon in this process instead of a detached one.
pub const FOREGROUND_FLAG: &str = "--menubar-foreground";

/// Terminals offered in the menu when installed: name, bundle id and the arguments that make them run a
/// command. Without arguments, the app opens an executable directly.
const TERMINALS: [(&str, &str, Option<&[&str]>); 6] = [
    ("Terminal", "com.apple.Terminal", None),
    ("Ghostty", "com.mitchellh.ghostty", None),
    ("iTerm", "com.googlecode.iterm2", None),
    ("WezTerm", "com.github.wez.wezterm", Some(&["start", "--"])),
    ("kitty", "net.kovidgoyal.kitty", Some(&[])),
    ("Alacritty", "org.alacritty", Some(&["-e"])),
];

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Text next to the icon; empty when nothing is happening.
fn title(s: &Snapshot) -> String {
    if let Some(secs) = s.engines.iter().filter_map(|e| e.stalled_for).max() {
        return format!("stall {}", duration(secs as f64));
    }
    let tps: f64 = s.engines.iter().map(|e| e.decode_tps).sum();
    if tps > 0.0 {
        return format!("{tps:.0} t/s");
    }
    let reading = s.engines.iter().filter(|e| !e.abandoned).filter_map(|e| e.log.current());
    match reading.filter(|r| r.phase == Phase::Prefill).max_by_key(|r| r.last_ts) {
        Some(r) => format!("read {:.0}%", r.prefill_done as f64 / r.to_process().max(1) as f64 * 100.0),
        None => String::new(),
    }
}

fn engine_lines(e: &EngineView) -> Vec<String> {
    if !e.has_token_data {
        return vec![format!("{}: GPU {:.0}%, {:.1} GiB", e.name, e.gpu, e.footprint as f64 / GIB)];
    }
    let current = e.log.current().filter(|_| !e.abandoned);
    let state = match (current, e.stalled_for) {
        (_, Some(secs)) => format!("no tokens for {}", duration(secs as f64)),
        (Some(r), _) if r.phase == Phase::Prefill => format!("reading the prompt, {:.0} t/s", r.prefill_tps),
        (Some(r), _) => {
            let what = if r.thinking { "thinking" } else { "writing" };
            format!("{what}, {:.0} t/s, {} tokens", e.decode_tps, thousands(r.generated))
        }
        _ => "waiting for requests".into(),
    };
    let mut out = vec![format!("{}: {state}", e.name)];
    if let Some(r) = e.log.current().or(e.log.done.front()) {
        let ctx = match e.ctx_max {
            Some(max) => format!("{:.0}% full", r.ctx_pos as f64 / max as f64 * 100.0),
            None => format!("{} tokens", thousands(r.ctx_pos)),
        };
        let hit = r.cached as f64 / r.prompt.max(1) as f64 * 100.0;
        out.push(format!("Context {ctx}, KV cache reuse {hit:.0}%"));
    }
    out
}

/// Problems first, the worst on top.
fn lines(s: &Snapshot) -> Vec<String> {
    let mut alerts: Vec<_> = s.alerts.iter().collect();
    alerts.sort_by_key(|a| a.level != Level::Bad);
    let mut out: Vec<String> =
        alerts.iter().map(|a| format!("{} {}", if a.level == Level::Bad { "✖" } else { "▲" }, a.text)).collect();
    out.extend(s.engines.iter().flat_map(engine_lines));
    if s.engines.is_empty() {
        out.push("No model running".into());
    }
    let y = &s.system;
    let temp = y.temp.gpu_temp_avg.map(|t| format!(", {t:.0}°C")).unwrap_or_default();
    out.push(format!("GPU {:.0}%, {:.0} W{temp}", f64::from(y.gpu_active_ratio) * 100.0, y.gpu_power));
    out.push(format!("Memory {:.0} of {:.0} GiB", y.memory.ram_usage as f64 / GIB, y.memory.ram_total as f64 / GIB));
    out
}

fn agent_path() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("HOME")?).join(format!("Library/LaunchAgents/{AGENT}.plist")))
}

/// launchd restarts the icon when it ends badly; Quit ends it well, so it stays closed.
fn agent_plist(exe: &str) -> String {
    let exe = exe.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>{AGENT}</string>
    <key>ProgramArguments</key><array><string>{exe}</string><string>{FOREGROUND_FLAG}</string></array>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
    <key>LimitLoadToSessionType</key><string>Aqua</string>
</dict>
</plist>
"#
    )
}

fn write_agent(path: &Path) -> Res<()> {
    std::fs::create_dir_all(path.parent().ok_or("no parent folder")?)?;
    Ok(std::fs::write(path, agent_plist(&std::env::current_exe()?.to_string_lossy()))?)
}

/// Adds or removes the login agent; it takes effect from the next login.
fn set_login(path: &Path, on: bool) -> Res<()> {
    if on {
        write_agent(path)?;
    } else if path.exists() {
        std::fs::remove_file(path)?;
    }
    Ok(())
}

fn login_enabled() -> bool {
    agent_path().is_some_and(|p| p.exists())
}

/// Bundle id of the chosen terminal; None is the system default.
fn chosen_terminal() -> Option<String> {
    let id = NSUserDefaults::standardUserDefaults().stringForKey(ns_string!("terminal"))?.to_string();
    // It may have been uninstalled since.
    installed(&id).then_some(id)
}

fn installed(id: &str) -> bool {
    NSWorkspace::sharedWorkspace().URLForApplicationWithBundleIdentifier(&NSString::from_str(id)).is_some()
}

/// Arguments of `/usr/bin/open` that run `exe` in the given terminal.
fn open_args(terminal: Option<&str>, exe: &str) -> Vec<String> {
    let known = terminal.and_then(|id| TERMINALS.iter().find(|t| t.1 == id));
    let args: Vec<&str> = match known {
        None => vec![exe],
        Some((_, id, None)) => vec!["-b", id, exe],
        Some((_, id, Some(before))) => [&["-n", "-b", id, "--args"], *before, &[exe]].concat(),
    };
    args.into_iter().map(Into::into).collect()
}

struct Ivars {
    login: Cell<bool>,
}

define_class!(
    // SAFETY: NSObject has no subclassing requirements and the class does not implement Drop.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "AitopMenuTarget"]
    #[ivars = Ivars]
    struct Target;

    impl Target {
        #[unsafe(method(openAitop:))]
        fn open_aitop(&self, _sender: Option<&AnyObject>) {
            if let Ok(exe) = std::env::current_exe() {
                let args = open_args(chosen_terminal().as_deref(), &exe.to_string_lossy());
                let _ = Command::new("/usr/bin/open").args(args).status();
            }
        }

        /// The item's tag is the position in TERMINALS, -1 for the system default.
        #[unsafe(method(chooseTerminal:))]
        fn choose_terminal(&self, sender: Option<&NSMenuItem>) {
            let Some(item) = sender else { return };
            let defaults = NSUserDefaults::standardUserDefaults();
            let key = ns_string!("terminal");
            match usize::try_from(item.tag()).ok().and_then(|n| TERMINALS.get(n)) {
                Some(t) => unsafe { defaults.setObject_forKey(Some(&NSString::from_str(t.1)), key) },
                None => defaults.removeObjectForKey(key),
            }
            if let Some(menu) = unsafe { item.menu() } {
                for i in menu.itemArray() {
                    i.setState((i.tag() == item.tag()) as isize);
                }
            }
        }

        #[unsafe(method(toggleLogin:))]
        fn toggle_login(&self, sender: Option<&NSMenuItem>) {
            let on = !self.ivars().login.get();
            if agent_path().is_some_and(|p| set_login(&p, on).is_ok()) {
                self.ivars().login.set(on);
                if let Some(item) = sender {
                    item.setState(on as isize);
                }
            }
        }
    }
);

impl Target {
    fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(Ivars { login: Cell::new(login_enabled()) });
        unsafe { msg_send![super(this), init] }
    }
}

struct Bar {
    item: Retained<NSStatusItem>,
    menu: Retained<NSMenu>,
    info: Vec<Retained<NSMenuItem>>,
    /// The menu keeps only a weak reference to its target.
    target: Retained<Target>,
}

fn menu_item(mtm: MainThreadMarker, title: &str, action: Option<objc2::runtime::Sel>, key: &str) -> Retained<NSMenuItem> {
    unsafe {
        NSMenuItem::initWithTitle_action_keyEquivalent(
            NSMenuItem::alloc(mtm),
            &NSString::from_str(title),
            action,
            &NSString::from_str(key),
        )
    }
}

/// "Terminal App": the system default and the known terminals that are installed.
fn terminal_menu(mtm: MainThreadMarker, target: &Target) -> Retained<NSMenuItem> {
    let chosen = chosen_terminal();
    let menu = NSMenu::new(mtm);
    let add = |title: &str, tag: isize, on: bool| {
        let i = menu_item(mtm, title, Some(sel!(chooseTerminal:)), "");
        i.setTag(tag);
        i.setState(on as isize);
        unsafe { i.setTarget(Some(target)) };
        menu.addItem(&i);
    };
    add("System Default", -1, chosen.is_none());
    for (n, (name, id, _)) in TERMINALS.iter().enumerate().filter(|(_, t)| installed(t.1)) {
        add(name, n as isize, chosen.as_deref() == Some(id));
    }
    let item = menu_item(mtm, "Terminal App", None, "");
    item.setSubmenu(Some(&menu));
    item
}

impl Bar {
    fn new(mtm: MainThreadMarker) -> Self {
        let item = NSStatusBar::systemStatusBar().statusItemWithLength(NSVariableStatusItemLength);
        if let Some(button) = item.button(mtm) {
            let symbol = |name: &NSString| {
                NSImage::imageWithSystemSymbolName_accessibilityDescription(name, Some(ns_string!("aitop")))
            };
            if let Some(image) = symbol(ns_string!("brain")).or_else(|| symbol(ns_string!("cpu"))) {
                button.setImage(Some(&image));
            }
            button.setImagePosition(NSCellImagePosition::ImageLeading);
            // Fixed-width digits, so the neighbours do not jump at every update.
            button.setFont(Some(&NSFont::monospacedDigitSystemFontOfSize_weight(0.0, 0.0)));
        }
        let menu = NSMenu::new(mtm);
        let target = Target::new(mtm);
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        let open = menu_item(mtm, "Open aitop", Some(sel!(openAitop:)), "");
        let login = menu_item(mtm, "Start at Login", Some(sel!(toggleLogin:)), "");
        login.setState(login_enabled() as isize);
        for i in [&open, &login] {
            unsafe { i.setTarget(Some(&target)) };
        }
        menu.addItem(&open);
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        menu.addItem(&terminal_menu(mtm, &target));
        menu.addItem(&login);
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        menu.addItem(&menu_item(mtm, "Quit aitop", Some(sel!(terminate:)), "q"));
        item.setMenu(Some(&menu));
        Bar { item, menu, info: vec![], target }
    }

    fn update(&mut self, mtm: MainThreadMarker, title: &str, lines: &[String]) {
        if let Some(button) = self.item.button(mtm) {
            button.setTitle(&NSString::from_str(title));
        }
        // Items are updated in place: rebuilding them would disturb an open menu.
        while self.info.len() > lines.len() {
            if let Some(i) = self.info.pop() {
                self.menu.removeItem(&i);
            }
        }
        for (n, line) in lines.iter().enumerate() {
            match self.info.get(n) {
                Some(i) => i.setTitle(&NSString::from_str(line)),
                None => {
                    // Without an action macOS draws the text too faint to read; the details are one click away.
                    let i = menu_item(mtm, line, Some(sel!(openAitop:)), "");
                    unsafe { i.setTarget(Some(&self.target)) };
                    self.menu.insertItem_atIndex(&i, n as isize);
                    self.info.push(i);
                }
            }
        }
    }
}

thread_local! {
    static BAR: RefCell<Option<Bar>> = const { RefCell::new(None) };
}

fn show(title: String, lines: Vec<String>) {
    DispatchQueue::main().exec_async(move || {
        let Some(mtm) = MainThreadMarker::new() else { return };
        BAR.with_borrow_mut(|b| {
            if let Some(b) = b {
                b.update(mtm, &title, &lines);
            }
        });
    });
}

/// Held for the whole life of the icon, so a second one does not appear next to it.
fn single_instance() -> Res<Option<std::fs::File>> {
    use std::os::fd::AsRawFd;
    let f = std::fs::File::create(std::env::temp_dir().join("aitop-menubar.lock"))?;
    let locked = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0;
    Ok(locked.then_some(f))
}

fn launchctl(args: &[&str]) -> bool {
    let mut c = Command::new("/bin/launchctl");
    c.args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    c.status().is_ok_and(|s| s.success())
}

/// Hands the icon to launchd, so it does not end with the terminal or app that started it.
fn start_with_launchd() -> Res<()> {
    // Without Start at Login the file is needed only now: launchd reads it once.
    let path = match agent_path() {
        Some(p) if p.exists() => p,
        _ => std::env::temp_dir().join(format!("{AGENT}.plist")),
    };
    write_agent(&path)?;
    let domain = format!("gui/{}", unsafe { libc::getuid() });
    // After Quit the old job is still loaded, and unloading it can take a moment.
    launchctl(&["bootout", &format!("{domain}/{AGENT}")]);
    for _ in 0..10 {
        if launchctl(&["bootstrap", &domain, &path.to_string_lossy()]) {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    Err("launchd did not start the icon".into())
}

pub fn launch() -> Res<()> {
    if single_instance()?.is_none() {
        println!("aitop is already in the menu bar");
        return Ok(());
    }
    // launchd refuses when the login item is switched off in System Settings.
    if start_with_launchd().is_err() {
        start_detached()?;
    }
    println!("aitop is in the menu bar. To stop it, choose Quit aitop from its menu.");
    Ok(())
}

/// Starts the icon in its own session, so closing the terminal does not close it.
fn start_detached() -> Res<()> {
    let mut c = Command::new(std::env::current_exe()?);
    c.arg(FOREGROUND_FLAG).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    unsafe {
        c.pre_exec(|| {
            libc::setsid();
            Ok(())
        })
    };
    c.spawn()?;
    Ok(())
}

pub fn run() -> Res<()> {
    let Some(_lock) = single_instance()? else { return Ok(()) };
    let mtm = MainThreadMarker::new().ok_or("the menu bar needs the main thread")?;
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    BAR.set(Some(Bar::new(mtm)));
    crate::sample_in_background(INTERVAL_MS, |r| {
        match r {
            Ok(s) => show(title(&s), lines(&s)),
            Err(e) => show("error".into(), vec![format!("Sampling stopped: {e}")]),
        }
        true
    });
    app.run();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn login_agent_is_valid_and_removable() {
        let path = std::env::temp_dir().join(format!("aitop-test-{}/{AGENT}.plist", std::process::id()));
        set_login(&path, true).unwrap();
        assert!(Command::new("/usr/bin/plutil").arg("-lint").arg(&path).status().unwrap().success());
        set_login(&path, false).unwrap();
        assert!(!path.exists());
        std::fs::remove_dir(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn opens_in_the_chosen_terminal() {
        assert_eq!(open_args(None, "/x/aitop"), ["/x/aitop"]);
        assert_eq!(open_args(Some("gone.app"), "/x/aitop"), ["/x/aitop"]);
        assert_eq!(open_args(Some("com.mitchellh.ghostty"), "/x/aitop"), ["-b", "com.mitchellh.ghostty", "/x/aitop"]);
        let wez = ["-n", "-b", "com.github.wez.wezterm", "--args", "start", "--", "/x/aitop"];
        assert_eq!(open_args(Some("com.github.wez.wezterm"), "/x/aitop"), wez);
    }

    #[test]
    fn plist_escapes_the_path() {
        let p = agent_plist("/Users/a & b/aitop");
        assert!(p.contains("<string>/Users/a &amp; b/aitop</string>"));
        assert!(p.contains(FOREGROUND_FLAG));
        assert!(p.contains("<key>SuccessfulExit</key><false/>"));
    }
}
