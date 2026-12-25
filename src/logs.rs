//! Lettura dei log dei server: da qui arrivano token, contesto, cache e memoria pianificata.
//! Si estraggono solo numeri e stati, mai il testo di prompt o risposte.

use serde::Serialize;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

const MAX_DONE: usize = 200;
/// Al primo avvio si legge al massimo questa coda del log.
const MAX_BACKLOG: u64 = 16 * 1024 * 1024;
/// Un intervallo tra due righe di decode conta come stallo solo oltre questa durata.
const STALL_MIN_SECS: f64 = 10.0;
/// Esito assegnato alle richieste che il client ha chiuso: ds4 spesso non scrive nulla.
pub const CANCELLED: &str = "interrotta";

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    Prefill,
    Decode,
    Done,
}

#[derive(Clone, Debug, Serialize)]
pub struct Req {
    #[serde(skip)]
    key: String,
    pub start_ts: i64,
    pub last_ts: i64,
    pub phase: Phase,
    /// Token di prompt riusati dalla cache KV.
    pub cached: u64,
    /// Token di prompt totali (riusati + elaborati).
    pub prompt: u64,
    pub prefill_done: u64,
    pub prefill_tps: f64,
    pub prefill_secs: f64,
    /// Posizione attuale nel contesto.
    pub ctx_pos: u64,
    pub generated: u64,
    /// Velocità dell'ultimo blocco di token.
    pub live_tps: f64,
    pub decode_secs: f64,
    /// Secondi di decode in cui il server non ha prodotto token.
    pub stall_secs: f64,
    pub thinking: bool,
    pub finish: Option<String>,
    pub total_secs: f64,
    pub cache_miss: Option<String>,
}

impl Req {
    fn new(key: &str, ts: i64, cached: u64, prompt: u64) -> Self {
        Req {
            key: key.into(),
            start_ts: ts,
            last_ts: ts,
            phase: Phase::Prefill,
            cached,
            prompt,
            prefill_done: 0,
            prefill_tps: 0.0,
            prefill_secs: 0.0,
            ctx_pos: cached,
            generated: 0,
            live_tps: 0.0,
            decode_secs: 0.0,
            stall_secs: 0.0,
            thinking: false,
            finish: None,
            total_secs: 0.0,
            cache_miss: None,
        }
    }

    pub fn to_process(&self) -> u64 {
        self.prompt.saturating_sub(self.cached)
    }

    /// Velocità media di generazione, esclusi gli stalli.
    pub fn decode_tps(&self) -> f64 {
        let secs = self.decode_secs - self.stall_secs;
        if secs > 0.0 { self.generated as f64 / secs } else { 0.0 }
    }

    fn decode_progress(&mut self, ts: i64, generated: u64, secs: f64) {
        let tokens = generated.saturating_sub(self.generated) as f64;
        let interval = secs - self.decode_secs;
        let usual = self.decode_tps();
        if usual > 0.0 && interval > STALL_MIN_SECS {
            let expected = tokens / usual;
            if interval > expected * 5.0 {
                self.stall_secs += interval - expected;
            }
        }
        if interval > 0.0 {
            self.live_tps = tokens / interval;
        }
        self.phase = Phase::Decode;
        self.generated = generated;
        self.decode_secs = secs;
        self.ctx_pos = self.prompt + generated;
        self.last_ts = ts;
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Totals {
    pub requests: u64,
    pub errors: u64,
    /// Chiuse dal client prima della fine; non contano in `requests` né nei token.
    pub cancelled: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub generated_tokens: u64,
    pub stalled_requests: u64,
    pub stall_secs: f64,
}

/// Una voce della memoria pianificata dal motore, es. ("KV", 2.84).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MemPart {
    pub label: String,
    pub gib: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Ds4,
    MlxVlm,
}

/// Stato ricostruito dal log, relativo all'ultimo avvio del server.
#[derive(Clone, Debug, Default, Serialize)]
pub struct LogState {
    pub active: Vec<Req>,
    pub done: VecDeque<Req>,
    pub totals: Totals,
    pub mem_plan: Vec<MemPart>,
    #[serde(skip)]
    pending_miss: Option<String>,
    /// Il server elabora più richieste insieme (--batched-session).
    #[serde(skip)]
    pub batched: bool,
}

fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    // La chiave deve iniziare a inizio riga o dopo uno spazio.
    let mut from = 0;
    while let Some(i) = line[from..].find(key) {
        let at = from + i;
        if at == 0 || line.as_bytes()[at - 1] == b' ' {
            return line[at + key.len()..].split_whitespace().next();
        }
        from = at + key.len();
    }
    None
}

fn num<T: std::str::FromStr>(line: &str, key: &str) -> Option<T> {
    field(line, key)?.trim_end_matches(['s', ',']).parse().ok()
}

/// Durata in coda alla riga, es. "... 10.537s".
fn tail_secs(line: &str) -> Option<f64> {
    line.split_whitespace().last()?.strip_suffix('s')?.parse().ok()
}

/// "0..122789:122789" -> (0, 122789)
fn span(s: &str) -> Option<(u64, u64)> {
    let (a, rest) = s.split_once("..")?;
    let b = rest.split(':').next()?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

fn local_ts(y: i32, mo: i32, d: i32, h: i32, mi: i32, s: i32) -> i64 {
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    tm.tm_year = y - 1900;
    tm.tm_mon = mo - 1;
    tm.tm_mday = d;
    tm.tm_hour = h;
    tm.tm_min = mi;
    tm.tm_sec = s;
    tm.tm_isdst = -1;
    unsafe { libc::mktime(&mut tm) }
}

fn hms(s: &str) -> Option<(i32, i32, i32)> {
    let mut p = s.split(':').map(|x| x.parse().ok());
    Some((p.next()??, p.next()??, p.next()??))
}

/// "1225 08:23:51 resto": il log di ds4 non riporta l'anno.
fn ds4_ts(line: &str, now: i64) -> Option<(i64, &str)> {
    let (date, rest) = line.split_once(' ')?;
    let (time, rest) = rest.split_once(' ')?;
    if date.len() != 4 || !date.is_ascii() {
        return None;
    }
    let (mo, d) = (date[..2].parse().ok()?, date[2..].parse().ok()?);
    let (h, mi, s) = hms(time)?;
    let year = unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&now, &mut tm);
        tm.tm_year + 1900
    };
    let ts = local_ts(year, mo, d, h, mi, s);
    let ts = if ts > now + 86_400 { local_ts(year - 1, mo, d, h, mi, s) } else { ts };
    Some((ts, rest))
}

/// "2026-12-19 13:46:16,954 - INFO - resto"
fn mlx_ts(line: &str) -> Option<(i64, &str)> {
    let (date, rest) = line.split_once(' ')?;
    let (time, rest) = rest.split_once(',')?;
    let mut p = date.split('-').map(|x| x.parse::<i32>().ok());
    let (y, mo, d) = (p.next()??, p.next()??, p.next()??);
    let (h, mi, s) = hms(time)?;
    let msg = rest.splitn(3, " - ").nth(2)?;
    Some((local_ts(y, mo, d, h, mi, s), msg))
}

impl LogState {
    fn reset(&mut self) {
        *self = LogState { batched: self.batched, ..Default::default() };
    }

    /// La richiesta aperta con l'attività più recente.
    pub fn current(&self) -> Option<&Req> {
        self.active.iter().max_by_key(|r| r.last_ts)
    }

    fn finish(&mut self, i: usize, ts: i64, reason: &str, total: f64) {
        let mut r = self.active.remove(i);
        r.phase = Phase::Done;
        r.last_ts = ts;
        r.finish = Some(reason.into());
        r.total_secs = total;
        let t = &mut self.totals;
        if reason == CANCELLED {
            t.cancelled += 1;
        } else {
            t.requests += 1;
            t.errors += u64::from(reason == "error");
            t.prompt_tokens += r.prompt;
            t.cached_tokens += r.cached;
            t.generated_tokens += r.generated;
        }
        if r.stall_secs > 0.0 {
            t.stalled_requests += 1;
            t.stall_secs += r.stall_secs;
        }
        self.done.push_front(r);
        self.done.truncate(MAX_DONE);
    }

    fn cancel(&mut self, i: usize) {
        let r = &self.active[i];
        let (ts, secs) = (r.last_ts, (r.last_ts - r.start_ts) as f64);
        self.finish(i, ts, CANCELLED, secs);
    }

    pub fn line(&mut self, format: Format, line: &str, now: i64) {
        match format {
            Format::Ds4 => self.ds4(line, now),
            Format::MlxVlm => self.mlx(line),
        };
    }

    fn ds4(&mut self, line: &str, now: i64) -> Option<()> {
        // Prima riga utile di ogni avvio: azzera tutto ciò che era del processo precedente.
        if let Some(plan) = line.strip_prefix("ds4: memory: ") {
            self.reset();
            self.mem_plan = parse_mem_plan(plan);
            return None;
        }
        let (ts, msg) = ds4_ts(line, now)?;
        let msg = msg.strip_prefix("ds4-server: ")?;

        if msg.starts_with("live kv cache miss") {
            self.pending_miss = field(msg, "reason=").map(Into::into);
            return None;
        }
        if !(msg.starts_with("chat ") || msg.starts_with("completion ")) {
            return None;
        }
        let ctx = field(msg, "ctx=")?;
        let (a, b) = span(ctx)?;

        if msg.ends_with("prompt start") {
            // Senza batching c'è una richiesta alla volta: se ne parte un'altra, la precedente è chiusa.
            while !self.batched && !self.active.is_empty() {
                self.cancel(0);
            }
            let mut r = Req::new(ctx, ts, a, b);
            r.cache_miss = self.pending_miss.take();
            self.active.push(r);
            return None;
        }
        if msg.contains(" decoding chunk=") {
            // Le righe di decode non hanno un id: si riconoscono dalla posizione nel contesto.
            let i = match self.active.iter().position(|r| r.prompt + r.generated == a) {
                Some(i) => i,
                None if self.active.len() == 1 => 0,
                None => return None,
            };
            let r = &mut self.active[i];
            r.thinking = msg.contains(" THINKING ");
            r.decode_progress(ts, num(msg, "gen=")?, tail_secs(msg)?);
            r.ctx_pos = b;
            return None;
        }
        let i = self.active.iter().position(|r| r.key == ctx)?;
        if let Some(reason) = field(msg, "finish=") {
            // L'ultimo totale fa fede anche se il decode è durato meno di un blocco.
            self.active[i].generated = num(msg, "gen=").unwrap_or(self.active[i].generated);
            self.finish(i, ts, reason, tail_secs(msg).unwrap_or(0.0));
            return None;
        }
        if msg.contains("stream closed during prefill") || msg.ends_with("headers failed") {
            self.cancel(i);
            return None;
        }
        let r = &mut self.active[i];
        if msg.contains(" prompt done ") {
            r.prefill_secs = tail_secs(msg)?;
            r.prefill_done = r.to_process();
            if r.prefill_secs > 0.0 {
                r.prefill_tps = r.prefill_done as f64 / r.prefill_secs;
            }
            r.ctx_pos = r.prompt;
            r.phase = Phase::Decode;
            r.last_ts = ts;
        } else if let Some((_, rest)) = msg.split_once(" chunk ") {
            r.prefill_done = rest.split('/').next()?.parse().ok()?;
            r.prefill_secs = tail_secs(msg)?;
            r.prefill_tps = num(msg, "avg=")?;
            r.ctx_pos = r.cached + r.prefill_done;
            r.last_ts = ts;
        }
        None
    }

    fn mlx(&mut self, line: &str) -> Option<()> {
        let (ts, msg) = mlx_ts(line)?;
        if msg.starts_with("Loading model") {
            self.reset();
            return None;
        }
        let id = field(msg, "request=")?;
        if msg.starts_with("Prefill started") {
            self.active.push(Req::new(id, ts, 0, num(msg, "prompt_tokens=")?));
            return None;
        }
        let i = self.active.iter().position(|r| r.key == id)?;
        let r = &mut self.active[i];
        if msg.starts_with("Prefill progress") {
            r.prefill_done = field(msg, "tokens=")?.split('/').next()?.parse().ok()?;
            r.ctx_pos = r.prefill_done;
            r.last_ts = ts;
        } else if msg.starts_with("Prefill completed") {
            r.cached = num(msg, "cached_tokens=").unwrap_or(0);
            r.prefill_done = r.to_process();
            r.prefill_secs = num(msg, "elapsed=")?;
            r.prefill_tps = num(msg, "rate=")?;
            r.ctx_pos = r.prompt;
            r.phase = Phase::Decode;
            r.last_ts = ts;
        } else if msg.starts_with("Decode progress") || msg.starts_with("Decode completed") {
            r.decode_progress(ts, num(msg, "generated_tokens=")?, num(msg, "elapsed=")?);
            if let Some(reason) = field(msg, "finish_reason=") {
                let total = r.prefill_secs + r.decode_secs;
                self.finish(i, ts, reason, total);
            }
        }
        None
    }
}

/// "KV 2.84 GiB (raw 2.25 + compressed 0.59) + buffers 0.85 GiB + resident model 51.37 GiB = 55.07 GiB planned"
fn parse_mem_plan(s: &str) -> Vec<MemPart> {
    let mut flat = String::new();
    let mut depth = 0;
    for c in s.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ if depth == 0 => flat.push(c),
            _ => {}
        }
    }
    let parts = flat.split(" = ").next().unwrap_or("");
    parts
        .split(" + ")
        .filter_map(|p| {
            let (label, gib) = p.trim().strip_suffix("GiB")?.trim().rsplit_once(' ')?;
            Some(MemPart { label: label.trim().into(), gib: gib.parse().ok()? })
        })
        .collect()
}

/// Segue un file di log, tollerando rotazione e troncamento.
pub struct Tail {
    pub path: PathBuf,
    pub format: Format,
    pub state: LogState,
    offset: u64,
    partial: Vec<u8>,
}

impl Tail {
    pub fn new(path: PathBuf, format: Format, batched: bool) -> Self {
        let state = LogState { batched, ..Default::default() };
        Tail { path, format, state, offset: 0, partial: vec![] }
    }

    pub fn poll(&mut self, now: i64) -> std::io::Result<()> {
        let mut f = File::open(&self.path)?;
        let len = f.metadata()?.len();
        if len < self.offset {
            // Troncato in place da rotate-logs.sh: si rilegge quello che è rimasto.
            let plan = std::mem::take(&mut self.state.mem_plan);
            self.state.reset();
            self.state.mem_plan = plan;
            self.offset = 0;
            self.partial.clear();
        }
        if len == self.offset {
            return Ok(());
        }
        if len - self.offset > MAX_BACKLOG {
            self.offset = len - MAX_BACKLOG;
            self.partial.clear();
        }
        f.seek(SeekFrom::Start(self.offset))?;
        let mut buf = std::mem::take(&mut self.partial);
        self.offset += f.take(len - self.offset).read_to_end(&mut buf)? as u64;
        let end = buf.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
        self.partial = buf.split_off(end);
        for line in String::from_utf8_lossy(&buf).lines() {
            self.state.line(self.format, line, now);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(format: Format, text: &str) -> LogState {
        feed_with(LogState::default(), format, text)
    }

    fn feed_with(mut s: LogState, format: Format, text: &str) -> LogState {
        let now = local_ts(2026, 12, 25, 9, 0, 0);
        text.lines().for_each(|l| s.line(format, l.trim(), now));
        s
    }

    const DS4: &str = "\
ds4: memory: KV 2.84 GiB (raw 2.25 + compressed 0.59) + buffers 0.85 GiB + resident model 51.37 GiB = 55.07 GiB planned
1225 08:20:57 ds4-server: live kv cache miss live=9 prompt=122789 common=4 vision=match reason=token-mismatch
1225 08:20:58 ds4-server: chat ctx=0..122789:122789 TOOLS prompt start
1225 08:23:54 ds4-server: chat ctx=0..122789:122789 TOOLS prefill chunk 120832/122789 (98.4%) chunk=692.29 t/s avg=706.48 t/s 171.034s
1225 08:23:57 ds4-server: chat ctx=0..122789:122789 TOOLS prompt done 174.227s
1225 08:23:58 ds4-server: chat ctx=122789..122839:50 gen=50 TOOLS THINKING decoding chunk=46.68 t/s avg=46.68 t/s 1.071s
1225 08:24:08 ds4-server: chat ctx=122839..123289:450 gen=500 TOOLS decoding chunk=41.97 t/s avg=47.45 t/s 10.537s";

    #[test]
    fn ds4_active_request() {
        let s = feed(Format::Ds4, DS4);
        let r = &s.active[0];
        assert_eq!((r.phase, r.generated, r.ctx_pos), (Phase::Decode, 500, 123_289));
        assert_eq!(r.cache_miss.as_deref(), Some("token-mismatch"));
        assert!((r.prefill_tps - 704.8).abs() < 0.1);
        assert_eq!(r.stall_secs, 0.0);
        assert_eq!(s.mem_plan.len(), 3);
        assert_eq!(s.mem_plan[2], MemPart { label: "resident model".into(), gib: 51.37 });
    }

    #[test]
    fn ds4_stall_is_measured_and_excluded_from_speed() {
        let s = feed(Format::Ds4, &format!("{DS4}
1225 08:27:03 ds4-server: chat ctx=123289..123307:18 gen=518 TOOLS decoding chunk=0.10 t/s avg=2.78 t/s 186.017s
1225 08:27:03 ds4-server: chat ctx=0..122789:122789 gen=518 TOOLS DSML_START DSML_END finish=tool_calls 360.244s"));
        assert!(s.active.is_empty());
        let r = &s.done[0];
        assert!((r.stall_secs - 175.1).abs() < 0.1, "{}", r.stall_secs);
        assert!((r.decode_tps() - 47.45).abs() < 0.1, "{}", r.decode_tps());
        assert_eq!((s.totals.requests, s.totals.stalled_requests), (1, 1));
    }

    #[test]
    fn ds4_interleaved_requests_and_restart() {
        let mut text = "\
1225 08:00:00 ds4-server: chat ctx=0..100:100 prompt start
1225 08:00:00 ds4-server: chat ctx=50..300:250 prompt start
1225 08:00:01 ds4-server: chat ctx=0..100:100 prompt done 0.500s
1225 08:00:01 ds4-server: chat ctx=50..300:250 prompt done 0.600s
1225 08:00:02 ds4-server: chat ctx=300..350:50 gen=50 decoding chunk=50.00 t/s avg=50.00 t/s 1.000s
1225 08:00:02 ds4-server: chat ctx=100..150:50 gen=50 decoding chunk=25.00 t/s avg=25.00 t/s 2.000s"
            .to_string();
        let s = feed_with(LogState { batched: true, ..Default::default() }, Format::Ds4, &text);
        assert_eq!(s.active[0].live_tps, 25.0);
        assert_eq!(s.active[1].live_tps, 50.0);
        text += "\nds4: memory: KV 1.00 GiB + buffers 1.00 GiB = 2.00 GiB planned";
        assert!(feed(Format::Ds4, &text).active.is_empty());
    }

    #[test]
    fn ds4_cancelled_requests_do_not_stay_open() {
        let s = feed(Format::Ds4, "\
1221 07:12:00 ds4-server: chat ctx=0..106217:106217 TOOLS prompt start
1221 07:14:35 ds4-server: chat ctx=0..106255:106255 TOOLS prompt start
1221 07:14:40 ds4-server: chat ctx=0..106255:106255 TOOLS stream closed during prefill
1221 07:14:41 ds4-server: chat ctx=0..10:10 prompt start");
        assert_eq!((s.active.len(), s.totals.cancelled, s.totals.requests), (1, 2, 0));
        assert_eq!(s.current().map(|r| r.prompt), Some(10));
    }

    #[test]
    fn mem_plan_with_expert_cache() {
        let p = parse_mem_plan("KV 0.79 GiB (raw 0.01 + compressed 0.78) + buffers 8.24 GiB + resident model 9.37 GiB + expert cache 80.51 GiB + prefill expert reserve 7.12 GiB = 106.03 GiB planned");
        let sum: f64 = p.iter().map(|x| x.gib).sum();
        assert_eq!(p.len(), 5);
        assert!((sum - 106.03).abs() < 0.01);
    }

    #[test]
    fn mlx_request() {
        let s = feed(Format::MlxVlm, "\
2026-12-19 13:46:09,100 - INFO - Prefill started: request=122e backend=continuous_batching prompt_tokens=17126 images=0 audio=0 videos=0
2026-12-19 13:46:12,100 - INFO - Prefill progress: request=122e tokens=8192/17126 (47.8%)
2026-12-19 13:46:16,900 - INFO - Prefill completed: request=122e prompt_tokens=17126 cached_tokens=1000 elapsed=7.770s rate=2204.1 tok/s
2026-12-19 13:46:16,954 - INFO - Decode completed: request=122e generated_tokens=2 elapsed=0.022s rate=44.8 tok/s finish_reason=stop");
        let r = &s.done[0];
        assert_eq!((r.prompt, r.cached, r.generated), (17126, 1000, 2));
        assert_eq!(r.finish.as_deref(), Some("stop"));
    }
}
