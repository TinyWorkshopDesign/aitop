mod logs;
mod monitor;
mod system;
mod ui;

use monitor::{Monitor, Snapshot};
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use std::sync::mpsc;
use std::time::Duration;

/// Campioni presi da --once e --json: abbastanza da misurare la GPU per processo.
const ONE_SHOT_SAMPLES: usize = 5;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const HELP: &str = "\
aitop: cosa sta facendo l'AI locale su questo Mac

  aitop                 schermata live
  aitop --once [LxA]    stampa una schermata (es. 120x44) ed esce
  aitop --json          stampa una fotografia in JSON ed esce

  --interval MS         intervallo di campionamento (default 1000, minimo 250)

Sola lettura: non contatta né modifica i server. Non serve sudo.";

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
            "--interval" => interval = it.next().ok_or("--interval richiede un valore")?.parse::<u32>()?.max(250),
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            other => return Err(format!("opzione sconosciuta: {other}\n\n{HELP}").into()),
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

fn live(interval: u32) -> Res<()> {
    // Il campionamento blocca per tutto l'intervallo: sta in un thread suo, così i tasti rispondono subito.
    let (tx, rx) = mpsc::channel::<Result<Snapshot, String>>();
    std::thread::spawn(move || {
        let mut m = match Monitor::new() {
            Ok(m) => m,
            Err(e) => {
                let _ = tx.send(Err(e.to_string()));
                return;
            }
        };
        loop {
            let r = m.sample(interval).map_err(|e| e.to_string());
            let stop = r.is_err();
            if tx.send(r).is_err() || stop {
                return;
            }
        }
    });

    let mut term = ratatui::try_init()?;
    let result = run(&mut term, &rx);
    ratatui::restore();
    result
}

fn run(term: &mut ratatui::DefaultTerminal, rx: &mpsc::Receiver<Result<Snapshot, String>>) -> Res<()> {
    let (mut shown, mut paused) = (None::<Snapshot>, false);
    term.draw(|f| f.render_widget("Prima misura in corso…", f.area()))?;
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
                Err(mpsc::TryRecvError::Disconnected) => return Err("campionamento interrotto".into()),
            }
        }
        if event::poll(Duration::from_millis(100))? {
            match event::read()? {
                Event::Key(k) if k.kind == KeyEventKind::Press => match k.code {
                    KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                    KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => return Ok(()),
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
