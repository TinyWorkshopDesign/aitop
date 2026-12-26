mod llama;
mod logs;
mod menubar;
mod monitor;
mod system;
mod theme;
mod ui;

use monitor::{Monitor, Snapshot};
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use std::sync::mpsc;
use std::time::Duration;

/// Samples taken by --once and --json: enough to measure per-process GPU.
const ONE_SHOT_SAMPLES: usize = 5;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const HELP: &str = "\
aitop: what local AI is doing on this Mac

  aitop                 live screen
  aitop --once [WxH]    print one screen (e.g. 120x44) and exit
  aitop --json          print one snapshot as JSON and exit
  aitop --menubar       show an icon in the menu bar, with a menu

  --interval MS         sampling interval (default 1000, minimum 250)
  --theme NAME          steel, green, amber or mono, for this run only;
                        the t key changes it and remembers it
  --version             print the version

Read-only: it reads the servers' logs and, for llama.cpp, GET /slots. No sudo needed.";

fn main() -> std::process::ExitCode {
    match start() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("aitop: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn start() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut once, mut json, mut size, mut interval) = (false, false, (120u16, 44u16), 1000u32);
    let mut it = args.iter().peekable();
    theme::load_saved();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => json = true,
            "--once" => {
                once = true;
                if let Some((w, h)) = it.peek().and_then(|v| v.split_once('x')) {
                    size = (w.parse()?, h.parse()?);
                    it.next();
                }
            }
            "--interval" => interval = it.next().ok_or("--interval needs a value")?.parse::<u32>()?.max(250),
            "--theme" => {
                let name = it.next().ok_or("--theme needs a name")?;
                if !theme::select(name) {
                    let known: Vec<_> = theme::THEMES.iter().map(|t| t.name).collect();
                    return Err(format!("unknown theme: {name} (choose from {})", known.join(", ")).into());
                }
            }
            "--menubar" => return menubar::launch(),
            menubar::FOREGROUND_FLAG => return menubar::run(),
            "-V" | "--version" => {
                println!("aitop {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            other => return Err(format!("unknown option: {other}\n\n{HELP}").into()),
        }
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&one_shot(interval)?)?);
        return Ok(());
    }
    if once {
        let snap = one_shot(interval)?;
        let mut t = ratatui::Terminal::new(ratatui::backend::TestBackend::new(size.0, size.1))?;
        t.draw(|f| ui::draw(f, &snap, false))?;
        let buf = t.backend().buffer();
        for y in 0..size.1 {
            let line: String = (0..size.0).map(|x| buf[(x, y)].symbol()).collect();
            println!("{}", line.trim_end());
        }
        return Ok(());
    }
    live(interval)
}

fn one_shot(interval: u32) -> Res<Snapshot> {
    let mut m = Monitor::new()?;
    for _ in 1..ONE_SHOT_SAMPLES {
        m.sample(interval)?;
    }
    m.sample(interval)
}

/// Sampling blocks for the whole interval: it runs in its own thread so the interface stays responsive.
/// Stops after an error, or when `f` returns false.
fn sample_in_background(interval: u32, mut f: impl FnMut(Result<Snapshot, String>) -> bool + Send + 'static) {
    std::thread::spawn(move || {
        let mut m = match Monitor::new() {
            Ok(m) => m,
            Err(e) => {
                f(Err(e.to_string()));
                return;
            }
        };
        loop {
            let r = m.sample(interval).map_err(|e| e.to_string());
            let stop = r.is_err();
            if !f(r) || stop {
                return;
            }
        }
    });
}

fn live(interval: u32) -> Res<()> {
    let (tx, rx) = mpsc::channel();
    sample_in_background(interval, move |r| tx.send(r).is_ok());

    let mut term = ratatui::try_init()?;
    theme::detect_background();
    let result = run(&mut term, &rx);
    ratatui::restore();
    result
}

fn run(term: &mut ratatui::DefaultTerminal, rx: &mpsc::Receiver<Result<Snapshot, String>>) -> Res<()> {
    let (mut shown, mut paused) = (None::<Snapshot>, false);
    term.draw(|f| f.render_widget("Taking the first measurement…", f.area()))?;
    loop {
        let mut dirty = false;
        loop {
            match rx.try_recv() {
                Ok(s) => {
                    let s = s?;
                    if !paused {
                        shown = Some(s);
                        dirty = true;
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return Err("sampling stopped".into()),
            }
        }
        if event::poll(Duration::from_millis(100))? {
            match event::read()? {
                Event::Key(k) if k.kind == KeyEventKind::Press => match k.code {
                    KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                    KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => return Ok(()),
                    KeyCode::Char('t') => {
                        theme::next();
                        dirty = true;
                    }
                    KeyCode::Char('p') | KeyCode::Char(' ') => {
                        paused = !paused;
                        dirty = true;
                    }
                    _ => {}
                },
                Event::Resize(..) => dirty = true,
                _ => {}
            }
        }
        if let Some(s) = shown.as_ref().filter(|_| dirty) {
            term.draw(|f| ui::draw(f, s, paused))?;
        }
    }
}
