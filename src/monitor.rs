//! Trova i motori AI in esecuzione e produce una fotografia al secondo.

use crate::logs::{Format, LogState, Phase, Tail};
use crate::system;
use macmon::{Metrics, Sampler};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

const HISTORY: usize = 400;
/// Ogni quanti campioni si cercano nuovi processi.
const DISCOVERY_EVERY: u32 = 3;
const DECODE_SILENCE: i64 = 10;
const PREFILL_SILENCE: i64 = 45;
/// Sotto questa percentuale di GPU il modello è considerato fermo.
const GPU_WORKING: f64 = 5.0;
/// macOS aggiorna il tempo GPU di un processo solo a fine command buffer, che può durare secondi:
/// su un singolo campione si leggerebbero 0% e poi 250%.
const GPU_WINDOW: Duration = Duration::from_secs(8);
const GIB: f64 = 1_073_741_824.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize)]
pub enum Kind {
    Ds4,
    MlxVlm,
    LlamaCpp,
    MlxLm,
    Ollama,
    Vllm,
}

impl Kind {
    fn detect(exe: &str, args: &[String]) -> Option<Kind> {
        let base = exe.rsplit('/').next()?.to_lowercase();
        match base.as_str() {
            "ds4-server" => return Some(Kind::Ds4),
            "llama-server" => return Some(Kind::LlamaCpp),
            "ollama" => return Some(Kind::Ollama),
            _ if !base.starts_with("python") => return None,
            _ => {}
        }
        // Per Python conta solo il modulo o lo script lanciato, non il resto degli argomenti.
        let target = args.iter().skip(1).find(|a| !a.starts_with('-'))?;
        let target = target.rsplit('/').next()?;
        if target.starts_with("mlx_vlm") {
            Some(Kind::MlxVlm)
        } else if target.starts_with("mlx_lm") {
            Some(Kind::MlxLm)
        } else if target == "vllm" {
            Some(Kind::Vllm)
        } else {
            None
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Kind::Ds4 => "DwarfStar (ds4)",
            Kind::MlxVlm => "mlx-vlm",
            Kind::LlamaCpp => "llama.cpp",
            Kind::MlxLm => "mlx-lm",
            Kind::Ollama => "Ollama",
            Kind::Vllm => "vLLM",
        }
    }

    fn log_format(self) -> Option<Format> {
        match self {
            Kind::Ds4 => Some(Format::Ds4),
            Kind::MlxVlm => Some(Format::MlxVlm),
            _ => None,
        }
    }
}

struct Engine {
    pid: i32,
    kind: Kind,
    name: String,
    model: String,
    port: Option<u16>,
    ctx_max: Option<u64>,
    tail: Option<Tail>,
    tps_history: VecDeque<f64>,
}

#[derive(Clone, Serialize)]
pub struct EngineView {
    pub pid: i32,
    pub kind: Kind,
    pub name: String,
    pub model: String,
    pub port: Option<u16>,
    pub ctx_max: Option<u64>,
    /// false = il motore non pubblica dati sui token che aitop sa leggere.
    pub has_token_data: bool,
    pub cpu: f64,
    pub gpu: f64,
    pub footprint: u64,
    pub decode_tps: f64,
    /// Secondi senza token mentre una richiesta è in corso e la GPU lavora, oltre la soglia normale.
    pub stalled_for: Option<i64>,
    /// Richiesta senza esito ma GPU ferma: di solito il client l'ha interrotta.
    pub abandoned: bool,
    pub log: LogState,
    #[serde(skip)]
    pub tps_history: VecDeque<f64>,
}

#[derive(Clone, Serialize)]
pub struct Proc {
    pub pid: i32,
    pub name: String,
    pub gpu: f64,
    /// None = processo di un altro utente, non leggibile senza sudo.
    pub cpu: Option<f64>,
    pub footprint: Option<u64>,
    pub is_engine: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Warn,
    Bad,
}

#[derive(Clone, Serialize)]
pub struct Alert {
    pub level: Level,
    pub text: String,
}

#[derive(Serialize)]
pub struct Snapshot {
    pub ts: i64,
    pub chip: String,
    pub gpu_cores: usize,
    pub alerts: Vec<Alert>,
    pub engines: Vec<EngineView>,
    pub procs: Vec<Proc>,
    /// Massimo di memoria che Metal può tenere residente, in byte.
    pub metal_limit: Option<u64>,
    pub system: Metrics,
    #[serde(skip)]
    pub gpu_history: VecDeque<f64>,
}

type Times = HashMap<i32, u64>;

pub struct Monitor {
    sampler: Sampler,
    engines: Vec<Engine>,
    /// Eseguibili già esaminati: evita di rileggere gli argomenti di ogni processo.
    seen: HashMap<i32, String>,
    ticks: u32,
    /// Letture (istante, CPU, GPU) dell'ultima GPU_WINDOW, dalla più vecchia.
    readings: VecDeque<(Instant, Times, Times)>,
    gpu_history: VecDeque<f64>,
}

fn push(h: &mut VecDeque<f64>, v: f64) {
    h.push_back(v);
    if h.len() > HISTORY {
        h.pop_front();
    }
}

fn arg<'a>(args: &'a [String], names: &[&str]) -> Option<&'a str> {
    args.iter().enumerate().find_map(|(i, a)| {
        if names.contains(&a.as_str()) {
            return args.get(i + 1).map(String::as_str);
        }
        let (k, v) = a.split_once('=')?;
        names.contains(&k).then_some(v)
    })
}

/// Alias dal registry del router (~/MLX/models.conf): alias|tipo|porta|cartella|id|
fn alias_for_port(port: u16) -> Option<String> {
    let path = std::env::var("AITOP_MODELS_CONF")
        .ok()
        .or_else(|| Some(format!("{}/MLX/models.conf", std::env::var("HOME").ok()?)))?;
    std::fs::read_to_string(path).ok()?.lines().filter(|l| !l.starts_with('#')).find_map(|l| {
        let mut f = l.split('|');
        let alias = f.next()?;
        (f.nth(1)?.trim().parse() == Ok(port)).then(|| alias.trim().to_string())
    })
}

impl Monitor {
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Monitor {
            sampler: Sampler::new()?,
            engines: vec![],
            seen: HashMap::new(),
            ticks: 0,
            readings: VecDeque::new(),
            gpu_history: VecDeque::new(),
        })
    }

    fn discover(&mut self) {
        let mut alive = HashMap::new();
        for pid in system::pids() {
            let Some(exe) = system::exe_path(pid) else { continue };
            // Un exec cambia l'eseguibile a parità di pid, quindi si confronta anche quello.
            if self.seen.get(&pid) != Some(&exe) {
                self.engines.retain(|e| e.pid != pid);
                self.engines.extend(Self::inspect(pid, &exe));
            }
            alive.insert(pid, exe);
        }
        self.engines.retain(|e| alive.contains_key(&e.pid));
        self.engines.sort_by_key(|e| e.port);
        self.seen = alive;
    }

    fn inspect(pid: i32, exe: &str) -> Option<Engine> {
        let base = exe.rsplit('/').next()?.to_lowercase();
        if !["ds4-server", "llama-server", "ollama"].contains(&base.as_str()) && !base.starts_with("python") {
            return None;
        }
        let args = system::argv(pid)?;
        let kind = Kind::detect(exe, &args)?;
        let port = arg(&args, &["--port"]).and_then(|p| p.parse().ok());
        let model = arg(&args, &["-m", "--model"]).unwrap_or("").trim_end_matches('/');
        let model = model.rsplit('/').next().unwrap_or("").trim_end_matches(".gguf").to_string();
        let name = port.and_then(alias_for_port).unwrap_or_else(|| kind.label().to_string());
        let tail = kind.log_format().and_then(|f| {
            let path = system::fd_file(pid, 2).or_else(|| system::fd_file(pid, 1))?;
            Some(Tail::new(path, f, args.iter().any(|a| a == "--batched-session")))
        });
        let ctx_max = arg(&args, &["--ctx", "-c", "--ctx-size"]).and_then(|c| c.parse().ok());
        Some(Engine { pid, kind, name, model, port, ctx_max, tail, tps_history: VecDeque::new() })
    }

    /// Blocca per `ms` millisecondi e restituisce i consumi misurati in quell'intervallo.
    pub fn sample(&mut self, ms: u32) -> Result<Snapshot, Box<dyn std::error::Error>> {
        if self.ticks % DISCOVERY_EVERY == 0 {
            self.discover();
        }
        self.ticks = self.ticks.wrapping_add(1);
        if self.readings.is_empty() {
            self.readings.push_back(self.times());
        }
        let system = self.sampler.get_metrics(ms)?;
        let cur = self.times();
        let pct = |now: &Times, old: &Times, since: Instant, pid: i32| -> Option<f64> {
            let v = *now.get(&pid)?;
            // Un processo appena apparso non ha ancora un intervallo su cui misurare.
            let used = v.saturating_sub(*old.get(&pid).unwrap_or(&v)) as f64;
            Some(used / (cur.0 - since).as_nanos().max(1) as f64 * 100.0)
        };
        let (last, oldest) = (self.readings.back().unwrap_or(&cur), self.readings.front().unwrap_or(&cur));
        let cpu_pct = |pid| pct(&cur.1, &last.1, last.0, pid);
        let gpu_pct = |pid| pct(&cur.2, &oldest.2, oldest.0, pid).unwrap_or(0.0).min(100.0);
        let now = system::now();

        let mut engines = vec![];
        for e in &mut self.engines {
            // Un log illeggibile non deve fermare il monitor: restano CPU, GPU e memoria.
            let readable = e.tail.as_mut().is_some_and(|t| t.poll(now).is_ok());
            let log = e.tail.as_ref().map(|t| t.state.clone()).unwrap_or_default();
            let silence = |r: &crate::logs::Req| now - r.last_ts;
            let decode_tps = log
                .active
                .iter()
                .filter(|r| r.phase == Phase::Decode && silence(r) < DECODE_SILENCE)
                .map(|r| r.live_tps)
                .sum();
            push(&mut e.tps_history, decode_tps);
            let gpu = gpu_pct(e.pid);
            let silent_for = log
                .current()
                .filter(|r| silence(r) >= if r.phase == Phase::Decode { DECODE_SILENCE } else { PREFILL_SILENCE })
                .map(silence);
            let working = gpu >= GPU_WORKING;
            engines.push(EngineView {
                pid: e.pid,
                kind: e.kind,
                name: e.name.clone(),
                model: e.model.clone(),
                port: e.port,
                ctx_max: e.ctx_max,
                has_token_data: readable,
                cpu: cpu_pct(e.pid).unwrap_or(0.0),
                gpu,
                footprint: system::usage(e.pid).map_or(0, |u| u.footprint),
                decode_tps,
                stalled_for: silent_for.filter(|_| working),
                abandoned: silent_for.is_some() && !working,
                log,
                tps_history: e.tps_history.clone(),
            });
        }

        let mut procs: Vec<Proc> = cur
            .2
            .keys()
            .map(|&pid| Proc {
                pid,
                name: self.proc_name(pid),
                gpu: gpu_pct(pid),
                cpu: cpu_pct(pid),
                footprint: system::usage(pid).map(|u| u.footprint),
                is_engine: self.engines.iter().any(|e| e.pid == pid),
            })
            .collect();
        procs.sort_by(|a, b| b.is_engine.cmp(&a.is_engine).then(b.gpu.total_cmp(&a.gpu)));
        procs.truncate(12);

        while self.readings.front().is_some_and(|r| cur.0 - r.0 > GPU_WINDOW) {
            self.readings.pop_front();
        }
        self.readings.push_back(cur);

        push(&mut self.gpu_history, f64::from(system.gpu_active_ratio) * 100.0);
        let metal_limit = system::sysctl_u32("iogpu.wired_limit_mb").filter(|&m| m > 0).map(|m| u64::from(m) << 20);
        let soc = self.sampler.get_soc_info();
        let mut s = Snapshot {
            ts: now,
            chip: soc.chip_name.clone(),
            gpu_cores: soc.gpu_cores as usize,
            alerts: vec![],
            engines,
            procs,
            metal_limit,
            system,
            gpu_history: self.gpu_history.clone(),
        };
        s.alerts = alerts(&s);
        Ok(s)
    }

    fn times(&self) -> (Instant, Times, Times) {
        let gpu = system::gpu_time_by_pid();
        let cpu = gpu
            .keys()
            .copied()
            .chain(self.engines.iter().map(|e| e.pid))
            .filter_map(|p| Some((p, system::usage(p)?.cpu_ns)))
            .collect();
        (Instant::now(), cpu, gpu)
    }

    fn proc_name(&self, pid: i32) -> String {
        let exe = self.seen.get(&pid).cloned().or_else(|| system::exe_path(pid));
        exe.and_then(|p| p.rsplit('/').next().map(Into::into)).unwrap_or_else(|| format!("pid {pid}"))
    }
}

pub fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push('.');
        }
        out.push(c);
    }
    out
}

fn alerts(s: &Snapshot) -> Vec<Alert> {
    let mut out = vec![];
    let mut add = |level, text| out.push(Alert { level, text });
    for e in &s.engines {
        let n = &e.name;
        if let Some(secs) = e.stalled_for {
            add(Level::Bad, format!("{n}: nessun token da {secs}s con una richiesta in corso (GPU del modello {:.0}%)", e.gpu));
        }
        let req = e.log.current().or(e.log.done.front());
        if let (Some(r), Some(max)) = (req, e.ctx_max) {
            let pct = r.ctx_pos as f64 / max as f64 * 100.0;
            if pct >= 90.0 {
                add(Level::Warn, format!("{n}: contesto pieno al {pct:.0}%, restano {} token", thousands(max.saturating_sub(r.ctx_pos))));
            }
        }
        if let Some(r) = req.filter(|r| r.to_process() > 20_000 && r.cached * 10 < r.prompt) {
            let why = r.cache_miss.as_deref().map(|m| format!(" ({m})")).unwrap_or_default();
            add(Level::Warn, format!("{n}: cache KV non riusata{why}, {} token di prompt riletti da capo", thousands(r.to_process())));
        }
        let t = &e.log.totals;
        if t.stalled_requests > 0 {
            add(Level::Warn, format!("{n}: {} richieste su {} hanno avuto stalli, {} persi in tutto", t.stalled_requests, t.requests, duration(t.stall_secs)));
        }
    }
    let m = &s.system.memory;
    match m.pressure_level {
        Some(2) => add(Level::Bad, "Memoria: pressione critica, macOS può chiudere i modelli".into()),
        Some(1) => add(Level::Warn, "Memoria: pressione alta".into()),
        _ => {}
    }
    if m.swap_usage as f64 > GIB {
        add(Level::Warn, format!("Memoria: {:.1} GiB in swap", m.swap_usage as f64 / GIB));
    }
    if let (Some(used), Some(limit)) = (s.system.gpu_mem_in_use, s.metal_limit) {
        if used as f64 > limit as f64 * 0.95 {
            add(Level::Bad, "GPU: memoria Metal quasi al limite".into());
        }
    }
    let busy = s.engines.iter().any(|e| !e.log.active.is_empty() && !e.abandoned);
    if let Some(p) = s.procs.iter().find(|p| busy && !p.is_engine && p.gpu > 15.0) {
        add(Level::Warn, format!("GPU: {} ne usa il {:.0}% mentre il modello lavora", p.name, p.gpu));
    }
    out
}

pub fn duration(secs: f64) -> String {
    let s = secs.round() as u64;
    match s {
        0..60 => format!("{s}s"),
        60..3600 => format!("{}m{:02}s", s / 60, s % 60),
        _ => format!("{}h{:02}m", s / 3600, s % 3600 / 60),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split(' ').map(Into::into).collect()
    }

    #[test]
    fn detects_engines_but_not_lookalikes() {
        let py = "/opt/homebrew/bin/python3.15";
        assert_eq!(Kind::detect("/x/ds4-server", &[]), Some(Kind::Ds4));
        assert_eq!(Kind::detect(py, &args("python -m mlx_vlm.server --port 8095")), Some(Kind::MlxVlm));
        assert_eq!(Kind::detect(py, &args("python /v/bin/mlx_lm.server")), Some(Kind::MlxLm));
        assert_eq!(Kind::detect(py, &args("python bench.py --engine mlx_vlm.server")), None);
        assert_eq!(Kind::detect("/bin/zsh", &args("zsh -c ds4-server")), None);
    }

    #[test]
    fn formats_numbers() {
        assert_eq!(thousands(122_789), "122.789");
        assert_eq!(thousands(12), "12");
        assert_eq!(duration(186.0), "3m06s");
        assert_eq!(arg(&args("x --port=81 -m a"), &["--port"]), Some("81"));
    }
}
