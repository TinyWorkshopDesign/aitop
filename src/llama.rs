//! llama.cpp: live data from the server's own read-only `GET /slots`.
//! Only the counters are deserialized, so prompt text is never kept even if the server includes it.

use crate::logs::{CANCELLED, LogState, Phase, Req};
use serde::Deserialize;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

/// A server in the middle of a batch answers late: better an old reading than a frozen screen.
const TIMEOUT: Duration = Duration::from_millis(500);
const MAX_REPLY: u64 = 16 * 1024 * 1024;

#[derive(Deserialize, Default)]
#[serde(default)]
struct Next {
    has_next_token: bool,
    n_decoded: u64,
}

/// A list in current versions, a single object in older ones.
#[derive(Deserialize)]
#[serde(untagged)]
enum NextToken {
    Many(Vec<Next>),
    One(Next),
}

#[derive(Deserialize)]
struct Slot {
    id: i64,
    #[serde(default)]
    n_ctx: u64,
    #[serde(default)]
    is_processing: bool,
    #[serde(default)]
    id_task: i64,
    #[serde(default)]
    n_prompt_tokens: u64,
    #[serde(default)]
    n_prompt_tokens_processed: u64,
    #[serde(default)]
    n_prompt_tokens_cache: u64,
    next_token: Option<NextToken>,
}

impl Slot {
    fn next(&self) -> (bool, u64) {
        match &self.next_token {
            Some(NextToken::Many(v)) => v.first().map_or((false, 0), |n| (n.has_next_token, n.n_decoded)),
            Some(NextToken::One(n)) => (n.has_next_token, n.n_decoded),
            None => (false, 0),
        }
    }
}

/// What is needed to turn successive readings of a request into times.
struct Track {
    task: i64,
    prefill: (Instant, u64),
    /// First reading with generated tokens.
    first: Option<(Instant, u64)>,
    /// Estimated seconds of generation before `first`, known from the second reading on.
    before: Option<f64>,
}

#[derive(Default)]
pub struct Slots {
    pub state: LogState,
    pub ctx_max: Option<u64>,
    /// None until the first answer; false if the server refuses (`--no-slots`, unknown API key).
    pub available: Option<bool>,
    tracks: HashMap<i64, Track>,
}

enum Reply {
    Slots(Vec<Slot>),
    Refused,
    Late,
}

fn fetch(addr: SocketAddr, key: Option<&str>) -> Reply {
    let get = || -> std::io::Result<Vec<u8>> {
        let mut c = TcpStream::connect_timeout(&addr, TIMEOUT)?;
        c.set_read_timeout(Some(TIMEOUT))?;
        c.set_write_timeout(Some(TIMEOUT))?;
        let auth = key.map(|k| format!("Authorization: Bearer {k}\r\n")).unwrap_or_default();
        // HTTP/1.0, so the reply is never chunked.
        write!(c, "GET /slots HTTP/1.0\r\nHost: {addr}\r\n{auth}\r\n")?;
        let mut out = vec![];
        c.take(MAX_REPLY).read_to_end(&mut out)?;
        Ok(out)
    };
    let Ok(raw) = get() else { return Reply::Late };
    let Some(split) = raw.windows(4).position(|w| w == b"\r\n\r\n") else { return Reply::Late };
    let status = raw.split(|&b| b == b' ').nth(1).unwrap_or_default();
    match status {
        b"200" => serde_json::from_slice(&raw[split + 4..]).map_or(Reply::Refused, Reply::Slots),
        // Still loading the model.
        b"503" => Reply::Late,
        _ => Reply::Refused,
    }
}

impl Slots {
    pub fn poll(&mut self, addr: SocketAddr, key: Option<&str>, now: i64) {
        match fetch(addr, key) {
            Reply::Slots(slots) => {
                self.available = Some(true);
                self.update(&slots, now, Instant::now());
            }
            Reply::Refused => self.available = Some(false),
            Reply::Late => {}
        }
    }

    fn update(&mut self, slots: &[Slot], now: i64, at: Instant) {
        self.ctx_max = slots.iter().map(|s| s.n_ctx).max().filter(|&n| n > 0);
        for s in slots {
            let same = self.tracks.get(&s.id).is_some_and(|t| t.task == s.id_task);
            if !same || !s.is_processing {
                self.close(s, same, now);
            }
            if s.is_processing && s.n_prompt_tokens > 0 {
                self.progress(s, now, at);
            }
        }
    }

    fn progress(&mut self, s: &Slot, now: i64, at: Instant) {
        let (_, decoded) = s.next();
        let key = s.id.to_string();
        // While generating, the server counts the new tokens as part of the prompt.
        let prompt = s.n_prompt_tokens.saturating_sub(decoded);
        let t = self.tracks.entry(s.id).or_insert_with(|| {
            self.state.active.push(Req::new(&key, now, 0, prompt));
            Track { task: s.id_task, prefill: (at, s.n_prompt_tokens_processed), first: None, before: None }
        });
        let Some(r) = self.state.active.iter_mut().find(|r| r.key == key) else { return };
        r.prompt = prompt;
        r.cached = s.n_prompt_tokens_cache;
        let read = s.n_prompt_tokens_processed;
        if read > r.prefill_done {
            r.prefill_secs = (at - t.prefill.0).as_secs_f64();
            if r.prefill_secs > 0.0 {
                r.prefill_tps = read.saturating_sub(t.prefill.1) as f64 / r.prefill_secs;
            }
            r.prefill_done = read;
            r.last_ts = now;
        }
        r.ctx_pos = r.cached + read + decoded;
        if decoded == 0 {
            return;
        }
        let Some((since, had)) = t.first else {
            t.first = Some((at, decoded));
            (r.phase, r.generated, r.last_ts) = (Phase::Decode, decoded, now);
            return;
        };
        let secs = (at - since).as_secs_f64();
        if decoded > r.generated && secs > 0.0 {
            let before = *t.before.get_or_insert_with(|| {
                let before = had as f64 * secs / (decoded - had) as f64;
                r.decode_secs = before;
                before
            });
            r.decode_progress(now, decoded, before + secs);
            r.ctx_pos = r.cached + read + decoded;
        }
    }

    /// Closes the slot's request, if there was one. `same`: the slot still describes it.
    fn close(&mut self, s: &Slot, same: bool, now: i64) {
        if self.tracks.remove(&s.id).is_none() {
            return;
        }
        let key = s.id.to_string();
        let Some(i) = self.state.active.iter().position(|r| r.key == key) else { return };
        let r = &mut self.state.active[i];
        if same {
            // At the end the slot keeps prompt + generated tokens, less the last one.
            let total = (s.n_prompt_tokens + 1).saturating_sub(r.prompt).max(r.generated);
            if r.live_tps > 0.0 {
                r.decode_secs += (total - r.generated) as f64 / r.live_tps;
            }
            r.generated = total;
            r.ctx_pos = r.prompt + total;
        }
        let secs = (r.prefill_secs + r.decode_secs).max((now - r.start_ts) as f64);
        let cancelled = same && s.next().0;
        self.state.finish(i, now, if cancelled { CANCELLED } else { "done" }, secs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (processing, task, n_prompt_tokens, processed, cache, has_next, decoded), as sent by b12977.
    fn slot(p: bool, task: i64, prompt: u64, read: u64, cache: u64, more: bool, dec: u64) -> Vec<Slot> {
        serde_json::from_str(&format!(
            r#"[{{"id":0,"n_ctx":8192,"is_processing":{p},"id_task":{task},"n_prompt_tokens":{prompt},
            "n_prompt_tokens_processed":{read},"n_prompt_tokens_cache":{cache},"prompt":"secret",
            "next_token":[{{"has_next_token":{more},"n_decoded":{dec}}}]}},{{"id":1,"n_ctx":8192,"is_processing":false}}]"#
        ))
        .unwrap()
    }

    fn run(steps: Vec<Vec<Slot>>) -> Slots {
        let (mut s, start) = (Slots::default(), Instant::now());
        for (n, step) in steps.iter().enumerate() {
            s.update(step, 1000 + n as i64, start + Duration::from_secs(n as u64));
        }
        s
    }

    #[test]
    fn follows_a_request_to_the_end() {
        let steps = || {
            vec![
                slot(true, 3, 1002, 0, 100, true, 0),
                slot(true, 3, 1002 + 100, 902, 100, true, 100),
                slot(true, 3, 1002 + 300, 902, 100, true, 300),
            ]
        };
        let s = run(steps());
        let r = s.state.current().unwrap();
        assert_eq!((r.prompt, r.cached, r.generated, r.ctx_pos), (1002, 100, 300, 1302));
        assert_eq!((r.live_tps, r.decode_tps(), s.ctx_max), (200.0, 200.0, Some(8192)));

        let mut end = steps();
        end.push(slot(false, 3, 1002 + 399, 0, 0, false, 0));
        let s = run(end);
        assert!(s.state.active.is_empty());
        let r = &s.state.done[0];
        assert_eq!((r.generated, r.finish.as_deref()), (400, Some("done")));
        assert!((r.decode_tps() - 200.0).abs() < 0.01);
    }

    #[test]
    fn next_task_closes_the_previous_and_rejected_ones_are_ignored() {
        let s = run(vec![slot(true, 3, 50, 40, 0, true, 10), slot(true, 9, 70, 60, 0, true, 10)]);
        assert_eq!((s.state.done.len(), s.state.active.len()), (1, 1));
        let s = run(vec![slot(false, 2, 0, 0, 0, true, 0)]);
        assert!(s.state.done.is_empty() && s.state.active.is_empty());
    }

    #[test]
    fn cancelled_request() {
        let s = run(vec![slot(true, 3, 60, 50, 0, true, 10), slot(false, 3, 80, 0, 0, true, 0)]);
        assert_eq!((s.state.totals.cancelled, s.state.totals.requests), (1, 0));
    }

    #[test]
    fn older_single_object() {
        let v: Vec<Slot> = serde_json::from_str(r#"[{"id":0,"next_token":{"has_next_token":true,"n_decoded":7}}]"#).unwrap();
        assert_eq!(v[0].next(), (true, 7));
    }
}
