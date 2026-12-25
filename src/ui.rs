use crate::logs::{Phase, Req};
use crate::monitor::{EngineView, Level, Snapshot, duration, thousands};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Paragraph, Row, Sparkline, Table};
use std::collections::VecDeque;

const GIB: f64 = 1_073_741_824.0;
const DIM: Color = Color::DarkGray;
const OK: Color = Color::Green;
const WARN: Color = Color::Yellow;
const BAD: Color = Color::Red;
const ACCENT: Color = Color::Cyan;
const MEM_COLORS: [Color; 5] = [Color::Magenta, Color::Blue, Color::Cyan, Color::LightMagenta, Color::LightBlue];

fn panel(title: &str) -> Block<'_> {
    Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(DIM))
        .title(Span::styled(format!(" {title} "), Style::new().fg(ACCENT).add_modifier(Modifier::BOLD)))
}

fn heat(pct: f64) -> Color {
    match pct {
        p if p >= 90.0 => BAD,
        p if p >= 70.0 => WARN,
        _ => OK,
    }
}

/// Barra a segmenti (frazione, colore); il resto è vuoto.
fn bar(width: usize, parts: &[(f64, Color)]) -> Vec<Span<'static>> {
    let (mut out, mut used, mut acc) = (vec![], 0, 0.0);
    for &(frac, color) in parts {
        acc += frac.max(0.0);
        let end = ((acc * width as f64).round() as usize).min(width);
        if end > used {
            out.push(Span::styled("■".repeat(end - used), Style::new().fg(color)));
            used = end;
        }
    }
    out.push(Span::styled("·".repeat(width - used), Style::new().fg(DIM)));
    out
}

fn dim(s: impl Into<String>) -> Span<'static> {
    Span::styled(s.into(), Style::new().fg(DIM))
}

fn clock(ts: i64) -> String {
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&ts, &mut tm) };
    format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec)
}

fn spark(f: &mut Frame, area: Rect, history: &VecDeque<f64>, max: Option<f64>, color: Color) {
    let n = area.width as usize;
    let skip = history.len().saturating_sub(n);
    // Riempito a sinistra, così il campione più recente resta sul bordo destro.
    let mut data = vec![0u64; n.saturating_sub(history.len())];
    data.extend(history.iter().skip(skip).map(|v| (v * 10.0) as u64));
    let mut s = Sparkline::default().data(data).style(Style::new().fg(color));
    if let Some(m) = max {
        s = s.max((m * 10.0) as u64);
    }
    f.render_widget(s, area);
}

pub fn draw(f: &mut Frame, s: &Snapshot, paused: bool) {
    let engines_h: u16 = if s.engines.is_empty() { 3 } else { s.engines.len() as u16 * 8 };
    let alerts_h = s.alerts.len().clamp(1, 5) as u16;
    // Se lo spazio non basta per tutto, lo storico delle richieste è il primo a sparire.
    let free = f.area().height.saturating_sub(2 + alerts_h + engines_h + 6);
    let middle_h = if free >= 13 { 9 } else { free };
    let [head, alerts, engines, memory, middle, requests, foot] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(alerts_h),
        Constraint::Length(engines_h),
        Constraint::Length(6),
        Constraint::Length(middle_h),
        Constraint::Min(0),
        Constraint::Length(1),
    ])
    .areas(f.area());

    let mut title = vec![
        Span::styled(" aitop ", Style::new().fg(Color::Black).bg(ACCENT).bold()),
        dim(format!("  {} · GPU {} core · {}", s.chip, s.gpu_cores, clock(s.ts))),
    ];
    if paused {
        title.push(Span::styled("  IN PAUSA", Style::new().fg(WARN).bold()));
    }
    f.render_widget(Line::from(title), head);
    draw_alerts(f, alerts, s);

    if s.engines.is_empty() {
        let text = Line::from(dim("Nessun modello in esecuzione. Appena ne parte uno compare qui."));
        f.render_widget(Paragraph::new(text).block(panel("Modelli")), engines);
    } else {
        let rows = Layout::vertical(vec![Constraint::Length(8); s.engines.len()]).split(engines);
        s.engines.iter().zip(rows.iter()).for_each(|(e, r)| draw_engine(f, *r, e, s));
    }
    draw_memory(f, memory, s);
    let [hw, procs] = Layout::horizontal([Constraint::Percentage(50); 2]).areas(middle);
    draw_hardware(f, hw, s);
    draw_procs(f, procs, s);
    draw_requests(f, requests, s);
    f.render_widget(Line::from(dim(" q esci   p pausa")), foot);
}

fn draw_alerts(f: &mut Frame, area: Rect, s: &Snapshot) {
    let lines: Vec<Line> = if s.alerts.is_empty() {
        vec![Line::from(Span::styled(" ✓ Tutto regolare", Style::new().fg(OK)))]
    } else {
        let mut sorted: Vec<_> = s.alerts.iter().collect();
        sorted.sort_by_key(|a| a.level != Level::Bad);
        sorted
            .iter()
            .map(|a| {
                let (icon, color) = if a.level == Level::Bad { ("✖", BAD) } else { ("▲", WARN) };
                Line::from(Span::styled(format!(" {icon} {}", a.text), Style::new().fg(color)))
            })
            .collect()
    };
    f.render_widget(Paragraph::new(lines), area);
}

fn draw_engine(f: &mut Frame, area: Rect, e: &EngineView, s: &Snapshot) {
    let port = e.port.map(|p| format!(" · :{p}")).unwrap_or_default();
    let title = format!("{} · {}{port}", e.name, e.kind.label());
    let block = panel(&title);
    let inner = block.inner(area);
    f.render_widget(block, area);
    // Sotto questa larghezza il grafico toglierebbe spazio al testo.
    let chart_w = if inner.width >= 80 { inner.width - 60 } else { 0 };
    let [left, right] = Layout::horizontal([Constraint::Min(0), Constraint::Length(chart_w)]).areas(inner);

    let mut lines = vec![Line::from(dim(e.model.clone()))];
    if !e.has_token_data {
        lines.push(Line::from(dim("Questo motore non fornisce dati sui token: vedi CPU, GPU e memoria sotto.")));
        f.render_widget(Paragraph::new(lines), inner);
        return;
    }
    let active = e.log.current().filter(|_| !e.abandoned);
    let shown = e.log.current().or(e.log.done.front());
    lines.push(status_line(e, active));

    if let Some(r) = shown {
        let pos = e.ctx_max.map_or(0.0, |m| r.ctx_pos as f64 / m as f64);
        let mut l = vec![Span::raw("Contesto  ")];
        if let Some(m) = e.ctx_max {
            l.extend(bar(20, &[(pos, heat(pos * 100.0))]));
            l.push(Span::raw(format!(" {:>3.0}%  ", pos * 100.0)));
            l.push(dim(format!("{} / {}", thousands(r.ctx_pos), thousands(m))));
        } else {
            l.push(Span::raw(format!("{} token", thousands(r.ctx_pos))));
        }
        lines.push(Line::from(l));

        let hit = if r.prompt > 0 { r.cached as f64 / r.prompt as f64 } else { 0.0 };
        let mut l = vec![Span::raw("Cache KV  ")];
        l.extend(bar(20, &[(hit, OK)]));
        l.push(Span::raw(format!(" {:>3.0}%  ", hit * 100.0)));
        l.push(dim(format!("{} letti da capo", thousands(r.to_process()))));
        lines.push(Line::from(l));
    }
    let t = &e.log.totals;
    let reuse = if t.prompt_tokens > 0 { t.cached_tokens as f64 / t.prompt_tokens as f64 * 100.0 } else { 0.0 };
    lines.push(Line::from(dim(format!(
        "Dall'avvio: {} richieste{}, {} token generati, cache {:.0}%",
        t.requests,
        if t.cancelled > 0 { format!(" (+{} interrotte)", t.cancelled) } else { String::new() },
        thousands(t.generated_tokens),
        reuse
    ))));
    let mut l = format!("GPU {:.0}%   CPU {:.0}%", e.gpu, e.cpu);
    if e.decode_tps > 0.0 && s.system.chip_power > 0.0 {
        l += &format!("   {:.2} J per token", f64::from(s.system.chip_power) / e.decode_tps);
    }
    lines.push(Line::from(Span::raw(l)));
    f.render_widget(Paragraph::new(lines), left);

    let [label, chart] = Layout::vertical([Constraint::Length(1), Constraint::Min(1)]).areas(right);
    let peak = e.tps_history.iter().copied().fold(0.0, f64::max);
    f.render_widget(Line::from(dim(format!("token/s generati, picco {peak:.0}"))), label);
    spark(f, chart, &e.tps_history, None, OK);
}

fn status_line(e: &EngineView, active: Option<&Req>) -> Line<'static> {
    let Some(r) = active else {
        return Line::from(dim(if e.abandoned {
            "In attesa (ultima richiesta senza esito, forse interrotta dal client)"
        } else {
            "In attesa di richieste"
        }));
    };
    let queue = match e.log.active.len() {
        1 => String::new(),
        n => format!("  (+{} in corso)", n - 1),
    };
    if let Some(secs) = e.stalled_for {
        return Line::from(Span::styled(format!("NESSUN TOKEN da {secs}s, richiesta ancora aperta{queue}"), Style::new().fg(BAD).bold()));
    }
    if r.phase == Phase::Prefill {
        let frac = r.prefill_done as f64 / r.to_process().max(1) as f64;
        let mut l = vec![Span::styled("Legge     ", Style::new().fg(Color::Blue).bold())];
        l.extend(bar(20, &[(frac, Color::Blue)]));
        l.push(Span::raw(format!(" {:>3.0}%  {:.0} t/s", frac * 100.0, r.prefill_tps)));
        if r.prefill_tps > 0.0 {
            let left = r.to_process().saturating_sub(r.prefill_done) as f64 / r.prefill_tps;
            l.push(dim(format!("  ancora {}{queue}", duration(left))));
        }
        return Line::from(l);
    }
    let what = if r.thinking { "Ragiona   " } else { "Scrive    " };
    Line::from(vec![
        Span::styled(what, Style::new().fg(OK).bold()),
        Span::styled(format!("{:.1} token/s", e.decode_tps), Style::new().bold()),
        dim(format!("   {} generati, media {:.1}{queue}", thousands(r.generated), r.decode_tps())),
    ])
}

fn draw_memory(f: &mut Frame, area: Rect, s: &Snapshot) {
    let m = &s.system.memory;
    let total = m.ram_total.max(1) as f64 / GIB;
    let used = m.ram_usage as f64 / GIB;
    let title = format!("Memoria unificata · {used:.0} di {total:.0} GiB");
    let block = panel(&title);
    let inner = block.inner(area);
    f.render_widget(block, area);

    let mut parts = vec![];
    let mut legend: Vec<Span> = vec![];
    let mut item = |label: String, gib: f64, color| {
        parts.push((gib / total, color));
        legend.push(Span::styled("■ ", Style::new().fg(color)));
        legend.push(Span::raw(format!("{label} ")));
        legend.push(dim(format!("{gib:.1}   ")));
    };
    let mut planned = 0.0;
    let mut color = MEM_COLORS.iter().cycle();
    for e in &s.engines {
        // Senza un piano nel log resta solo l'impronta misurata del processo.
        if e.log.mem_plan.is_empty() {
            let gib = e.footprint as f64 / GIB;
            planned += gib;
            item(e.name.clone(), gib, *color.next().unwrap_or(&ACCENT));
        }
        for p in &e.log.mem_plan {
            let label = match p.label.as_str() {
                "resident model" => "pesi",
                "buffers" => "buffer",
                "KV" => "cache KV",
                "expert cache" => "cache esperti",
                "prefill expert reserve" => "riserva prefill",
                other => other,
            };
            planned += p.gib;
            item(format!("{} {label}", e.name), p.gib, *color.next().unwrap_or(&ACCENT));
        }
    }
    item("resto del sistema".into(), (used - planned).max(0.0), Color::Gray);

    let gpu = match (s.system.gpu_mem_in_use, s.metal_limit) {
        (Some(u), Some(l)) => format!("Memoria in uso alla GPU {:.1} di {:.1} GiB ammessi da Metal", u as f64 / GIB, l as f64 / GIB),
        (Some(u), None) => format!("Memoria in uso alla GPU {:.1} GiB", u as f64 / GIB),
        _ => String::new(),
    };
    let pressure = match m.pressure_level {
        Some(0) => Span::styled("normale", Style::new().fg(OK)),
        Some(1) => Span::styled("alta", Style::new().fg(WARN)),
        Some(2) => Span::styled("critica", Style::new().fg(BAD)),
        _ => dim("n/d"),
    };
    let lines = vec![
        Line::from(bar(inner.width as usize, &parts)),
        Line::from(legend),
        Line::from(gpu),
        Line::from(vec![
            Span::raw("Pressione "),
            pressure,
            Span::raw(format!(
                "   Swap {:.1} GiB   Compressa {:.1} GiB",
                m.swap_usage as f64 / GIB,
                m.ram_compressed.unwrap_or(0) as f64 / GIB
            )),
        ]),
    ];
    f.render_widget(Paragraph::new(lines), inner);
}

fn draw_hardware(f: &mut Frame, area: Rect, s: &Snapshot) {
    let block = panel("GPU, CPU e consumi");
    let inner = block.inner(area);
    f.render_widget(block, area);
    let y = &s.system;
    let w = (inner.width as usize).saturating_sub(42).clamp(8, 40);
    let row = |name: String, ratio: f32, mhz: u32, watt: Option<f32>, temp: Option<f32>| {
        let p = f64::from(ratio) * 100.0;
        let mut l = vec![Span::raw(format!("{name:<6}"))];
        l.extend(bar(w, &[(p / 100.0, heat(p))]));
        l.push(Span::raw(format!(" {p:>3.0}%  {mhz:>4} MHz")));
        l.push(Span::raw(watt.map(|w| format!(" {w:>5.1} W")).unwrap_or_default()));
        l.push(Span::raw(temp.map(|t| format!(" {t:>3.0}°C")).unwrap_or_default()));
        Line::from(l)
    };
    let mut lines = vec![row("GPU".into(), y.gpu_active_ratio, y.gpu_freq_mhz, Some(y.gpu_power), y.temp.gpu_temp_avg)];
    for t in y.cpu_tiers.iter().rev() {
        lines.push(row(format!("CPU {}", t.label), t.active_ratio, t.freq_mhz, None, None));
    }
    let temp = y.temp.cpu_temp_avg.map(|t| format!(" {t:.0}°C")).unwrap_or_default();
    lines.push(Line::from(dim(format!(
        "CPU {:.1} W{temp}   RAM {:.1} W   chip {:.1} W   Mac {:.1} W",
        y.cpu_power, y.ram_power, y.chip_power, y.sys_power
    ))));
    let n = lines.len() as u16;
    let [text, chart] = Layout::vertical([Constraint::Length(n), Constraint::Min(0)]).areas(inner);
    f.render_widget(Paragraph::new(lines), text);
    spark(f, chart, &s.gpu_history, Some(100.0), Color::Blue);
}

fn draw_procs(f: &mut Frame, area: Rect, s: &Snapshot) {
    let rows = s.procs.iter().map(|p| {
        let style = if p.is_engine { Style::new().fg(ACCENT) } else { Style::new() };
        Row::new([
            p.name.clone(),
            format!("{:>5.1}%", p.gpu),
            p.cpu.map_or("     -".into(), |c| format!("{c:>5.1}%")),
            p.footprint.map_or("        -".into(), |b| format!("{:>6.1} GiB", b as f64 / GIB)),
        ])
        .style(style)
    });
    let widths = [Constraint::Min(16), Constraint::Length(6), Constraint::Length(6), Constraint::Length(10)];
    let header = Row::new(["processo", "   GPU", "   CPU", " RAM priv."]).style(Style::new().fg(DIM));
    f.render_widget(Table::new(rows, widths).header(header).block(panel("Chi usa la GPU")), area);
}

fn draw_requests(f: &mut Frame, area: Rect, s: &Snapshot) {
    let mut all: Vec<(&str, &Req)> =
        s.engines.iter().flat_map(|e| e.log.done.iter().map(move |r| (e.name.as_str(), r))).collect();
    all.sort_by_key(|(_, r)| std::cmp::Reverse(r.last_ts));
    // Una cella troppo stretta troncherebbe i numeri, falsandoli: meglio meno colonne.
    let cols: &[usize] = match area.width {
        98.. => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        74.. => &[0, 2, 3, 5, 6, 7, 8, 9],
        _ => &[0, 2, 5, 6, 7],
    };
    let pick = |cells: [String; 10]| Row::new(cols.iter().map(|&c| cells[c].clone()).collect::<Vec<_>>());
    let rows = all.iter().take(area.height as usize).map(|(name, r)| {
        let hit = if r.prompt > 0 { r.cached as f64 / r.prompt as f64 * 100.0 } else { 0.0 };
        let stall = if r.stall_secs > 0.0 { duration(r.stall_secs) } else { "-".into() };
        let color = if r.finish.as_deref() == Some("error") {
            BAD
        } else if r.stall_secs > 0.0 {
            WARN
        } else {
            Color::Reset
        };
        pick([
            clock(r.start_ts),
            name.to_string(),
            format!("{:>8}", thousands(r.prompt)),
            format!("{hit:>4.0}%"),
            format!("{:>6.0}", r.prefill_tps),
            format!("{:>8}", thousands(r.generated)),
            format!("{:>6.1}", r.decode_tps()),
            format!("{stall:>6}"),
            format!("{:>7}", duration(r.total_secs)),
            r.finish.clone().unwrap_or_default(),
        ])
        .style(Style::new().fg(color))
    });
    let widths = cols.iter().map(|&c| Constraint::Length([8, 14, 8, 5, 6, 8, 6, 6, 7, 10][c]));
    let header = pick(
        ["inizio", "modello", "  prompt", "cache", "lett/s", "generati", " gen/s", "stallo", " durata", "esito"]
            .map(Into::into),
    )
    .style(Style::new().fg(DIM));
    f.render_widget(Table::new(rows, widths).header(header).column_spacing(2).block(panel("Ultime richieste")), area);
}
