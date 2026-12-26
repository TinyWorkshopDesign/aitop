use crate::logs::{Phase, Req};
use crate::monitor::{EngineView, Kind, Level, Snapshot, duration, thousands};
use crate::theme;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Paragraph, Row, Sparkline, Table};
use std::collections::VecDeque;

const GIB: f64 = 1_073_741_824.0;
/// Borders and empty bars only: text uses `theme::secondary`.
const DIM: Color = Color::DarkGray;

fn panel(title: &str) -> Block<'_> {
    Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(DIM))
        // Without a color of its own the title takes the border's.
        .title(Span::styled(format!(" {title} "), Style::new().fg(Color::Reset).add_modifier(Modifier::BOLD)))
}

fn heat(pct: f64) -> Color {
    match pct {
        p if p >= 90.0 => theme::bad(),
        p if p >= 70.0 => theme::warn(),
        _ => theme::colors().tint,
    }
}

/// Segmented bar (fraction, color); the rest is empty.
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
    Span::styled(s.into(), Style::new().fg(theme::secondary()))
}

fn clock(ts: i64) -> String {
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&ts, &mut tm) };
    format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec)
}

fn spark(f: &mut Frame, area: Rect, history: &VecDeque<f64>, max: Option<f64>, color: Color) {
    let n = area.width as usize;
    let skip = history.len().saturating_sub(n);
    // Padded on the left so the latest sample stays at the right edge.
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
    // When there is not enough room, the request history is the first to go.
    let (mem_parts, legend) = memory_use(s, f.area().width.saturating_sub(2) as usize);
    let memory_h = 5 + legend.len() as u16;
    let free = f.area().height.saturating_sub(2 + alerts_h + engines_h + memory_h);
    let middle_h = match free {
        14.. => 10,
        13 => 9,
        _ => free,
    };
    let [head, alerts, engines, memory, middle, requests, foot] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(alerts_h),
        Constraint::Length(engines_h),
        Constraint::Length(memory_h),
        Constraint::Length(middle_h),
        Constraint::Min(0),
        Constraint::Length(1),
    ])
    .areas(f.area());

    let mut title = vec![
        Span::styled(" aitop ", Style::new().fg(theme::colors().tint).reversed().bold()),
        dim(format!("  {} · {}-core GPU · {}", s.chip, s.gpu_cores, clock(s.ts))),
    ];
    if paused {
        title.push(Span::styled("  PAUSED", Style::new().fg(theme::warn()).bold()));
    }
    f.render_widget(Line::from(title), head);
    draw_alerts(f, alerts, s);

    if s.engines.is_empty() {
        let text = Line::from(dim("No model running. As soon as one starts it shows up here."));
        f.render_widget(Paragraph::new(text).block(panel("Models")), engines);
    } else {
        let rows = Layout::vertical(vec![Constraint::Length(8); s.engines.len()]).split(engines);
        s.engines.iter().zip(rows.iter()).for_each(|(e, r)| draw_engine(f, *r, e, s));
    }
    draw_memory(f, memory, s, &mem_parts, legend);
    let [hw, procs] = Layout::horizontal([Constraint::Percentage(50); 2]).areas(middle);
    draw_hardware(f, hw, s);
    draw_procs(f, procs, s);
    draw_requests(f, requests, s);
    f.render_widget(Line::from(dim(format!(" q quit   p pause   t theme: {}", theme::current().name))), foot);
}

fn draw_alerts(f: &mut Frame, area: Rect, s: &Snapshot) {
    let lines: Vec<Line> = if s.alerts.is_empty() {
        vec![Line::from(dim(" ✓ All good"))]
    } else {
        let mut sorted: Vec<_> = s.alerts.iter().collect();
        sorted.sort_by_key(|a| a.level != Level::Bad);
        let room = area.height as usize;
        let shown = if sorted.len() > room { room.saturating_sub(1) } else { sorted.len() };
        let more = sorted.len() - shown;
        sorted
            .iter()
            .take(shown)
            .map(|a| {
                let (icon, color) = if a.level == Level::Bad { ("✖", theme::bad()) } else { ("▲", theme::warn()) };
                Line::from(Span::styled(format!(" {icon} {}", a.text), Style::new().fg(color)))
            })
            .chain((more > 0).then(|| Line::from(dim(format!("   +{more} more")))))
            .collect()
    };
    f.render_widget(Paragraph::new(lines), area);
}

fn draw_engine(f: &mut Frame, area: Rect, e: &EngineView, s: &Snapshot) {
    let port = e.port.map(|p| format!(" · :{p}")).unwrap_or_default();
    let label = e.kind.label();
    // Without an alias the name is already the engine's.
    let title = if e.name == label { format!("{label}{port}") } else { format!("{} · {label}{port}", e.name) };
    let block = panel(&title);
    let inner = block.inner(area);
    f.render_widget(block, area);
    // Below this width the chart would take room from the text.
    let chart_w = if inner.width >= 80 { inner.width - 60 } else { 0 };
    let [left, right] = Layout::horizontal([Constraint::Min(0), Constraint::Length(chart_w)]).areas(inner);

    let mut lines = vec![Line::from(dim(e.model.clone()))];
    if !e.has_token_data {
        lines.push(Line::from(dim(if e.kind == Kind::LlamaCpp {
            "The server refuses GET /slots: --no-slots, or an API key not given with --api-key."
        } else {
            "This engine provides no token data: see CPU, GPU and memory below."
        })));
        f.render_widget(Paragraph::new(lines), inner);
        return;
    }
    let active = e.log.current().filter(|_| !e.abandoned);
    let shown = e.log.current().or(e.log.done.front());
    lines.push(status_line(e, active));

    if let Some(r) = shown {
        let pos = e.ctx_max.map_or(0.0, |m| r.ctx_pos as f64 / m as f64);
        let mut l = vec![Span::raw("Context   ")];
        if let Some(m) = e.ctx_max {
            l.extend(bar(20, &[(pos, heat(pos * 100.0))]));
            l.push(Span::raw(format!(" {:>3.0}%  ", pos * 100.0)));
            l.push(dim(format!("{} / {}", thousands(r.ctx_pos), thousands(m))));
        } else {
            l.push(Span::raw(format!("{} tokens", thousands(r.ctx_pos))));
        }
        lines.push(Line::from(l));

        let hit = if r.prompt > 0 { r.cached as f64 / r.prompt as f64 } else { 0.0 };
        let mut l = vec![Span::raw("KV cache  ")];
        l.extend(bar(20, &[(hit, theme::colors().tint)]));
        l.push(Span::raw(format!(" {:>3.0}%  ", hit * 100.0)));
        l.push(dim(format!("{} not cached", thousands(r.to_process()))));
        lines.push(Line::from(l));
    }
    let t = &e.log.totals;
    let reuse = if t.prompt_tokens > 0 { t.cached_tokens as f64 / t.prompt_tokens as f64 * 100.0 } else { 0.0 };
    lines.push(Line::from(dim(format!(
        "{}: {} requests{}, {} tokens out, cache {:.0}%",
        // llama.cpp gives no history: only what aitop saw is counted.
        if e.kind == Kind::LlamaCpp { "Seen live" } else { "Since start" },
        t.requests,
        if t.cancelled > 0 { format!(", {} cancelled", t.cancelled) } else { String::new() },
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
    f.render_widget(Line::from(dim(format!("generated tokens/s, peak {peak:.0}"))).right_aligned(), label);
    spark(f, chart, &e.tps_history, None, theme::colors().tint);
}

fn status_line(e: &EngineView, active: Option<&Req>) -> Line<'static> {
    let Some(r) = active else {
        return Line::from(dim(if e.abandoned {
            "Idle (last request has no result, maybe cancelled by the client)"
        } else {
            "Waiting for requests"
        }));
    };
    let queue = match e.log.active.len() {
        1 => String::new(),
        n => format!("  (+{} open)", n - 1),
    };
    if let Some(secs) = e.stalled_for {
        return Line::from(Span::styled(format!("NO TOKENS for {secs}s, request still open{queue}"), Style::new().fg(theme::bad()).bold()));
    }
    if r.phase == Phase::Prefill {
        let frac = r.prefill_done as f64 / r.to_process().max(1) as f64;
        let mut l = vec![Span::styled("Reading   ", Style::new().fg(theme::colors().tint).bold())];
        l.extend(bar(20, &[(frac, theme::colors().tint)]));
        l.push(Span::raw(format!(" {:>3.0}%  {:.0} t/s", frac * 100.0, r.prefill_tps)));
        if r.prefill_tps > 0.0 {
            let left = r.to_process().saturating_sub(r.prefill_done) as f64 / r.prefill_tps;
            l.push(dim(format!("  {} left{queue}", duration(left))));
        }
        return Line::from(l);
    }
    let what = if r.thinking { "Thinking  " } else { "Writing   " };
    Line::from(vec![
        Span::styled(what, Style::new().fg(theme::colors().tint).bold()),
        Span::styled(format!("{:.1} tokens/s", e.decode_tps), Style::new().bold()),
        dim(format!("   {} generated, average {:.1}{queue}", thousands(r.generated), r.decode_tps())),
    ])
}

/// Segments of the memory bar, and their legend wrapped to `width`.
fn memory_use(s: &Snapshot, width: usize) -> (Vec<(f64, Color)>, Vec<Line<'static>>) {
    let total = s.system.memory.ram_total.max(1) as f64 / GIB;
    let used = s.system.memory.ram_usage as f64 / GIB;
    let mut items: Vec<(String, f64, Color)> = vec![];
    let mut colors = theme::colors().memory.iter().copied().cycle();
    let mut add = |label: String, gib: f64| items.push((label, gib, colors.next().unwrap_or_default()));
    let mut planned = 0.0;
    for e in &s.engines {
        // Without a plan in the log, only the measured process footprint is known.
        if e.log.mem_plan.is_empty() {
            let gib = e.footprint as f64 / GIB;
            planned += gib;
            add(e.name.clone(), gib);
        }
        for p in &e.log.mem_plan {
            let label = match p.label.as_str() {
                "resident model" => "weights",
                "KV" => "KV cache",
                "prefill expert reserve" => "prefill reserve",
                other => other,
            };
            planned += p.gib;
            add(format!("{} {label}", e.name), p.gib);
        }
    }
    items.push(("rest of the system".into(), (used - planned).max(0.0), theme::colors().memory_rest));

    let (mut lines, mut line, mut len) = (vec![], vec![], 0);
    for (label, gib, color) in &items {
        let text = format!("{label} ");
        let value = format!("{gib:.1}   ");
        let w = 2 + text.chars().count() + value.len();
        // The trailing spaces may overflow.
        if len > 0 && len + w - 3 > width {
            lines.push(Line::from(std::mem::take(&mut line)));
            len = 0;
        }
        line.extend([Span::styled("■ ", Style::new().fg(*color)), Span::raw(text), dim(value)]);
        len += w;
    }
    lines.push(Line::from(line));
    (items.iter().map(|(_, gib, c)| (gib / total, *c)).collect(), lines)
}

fn draw_memory(f: &mut Frame, area: Rect, s: &Snapshot, parts: &[(f64, Color)], legend: Vec<Line<'static>>) {
    let m = &s.system.memory;
    let title = format!("Unified memory · {:.0} of {:.0} GiB", m.ram_usage as f64 / GIB, m.ram_total as f64 / GIB);
    let block = panel(&title);
    let inner = block.inner(area);
    f.render_widget(block, area);

    let gpu = match (s.system.gpu_mem_in_use, s.metal_limit) {
        (Some(u), Some(l)) => format!("GPU memory in use {:.1} of {:.1} GiB allowed by Metal", u as f64 / GIB, l as f64 / GIB),
        (Some(u), None) => format!("GPU memory in use {:.1} GiB", u as f64 / GIB),
        _ => String::new(),
    };
    let pressure = match m.pressure_level {
        Some(0) => Span::raw("normal"),
        Some(1) => Span::styled("high", Style::new().fg(theme::warn())),
        Some(2) => Span::styled("critical", Style::new().fg(theme::bad())),
        _ => dim("n/a"),
    };
    let mut lines = vec![Line::from(bar(inner.width as usize, parts))];
    lines.extend(legend);
    lines.extend([
        Line::from(gpu),
        Line::from(vec![
            Span::raw("Pressure "),
            pressure,
            Span::raw(format!(
                "   Swap {:.1} GiB   Compressed {:.1} GiB",
                m.swap_usage as f64 / GIB,
                m.ram_compressed.unwrap_or(0) as f64 / GIB
            )),
        ]),
    ]);
    f.render_widget(Paragraph::new(lines), inner);
}

fn draw_hardware(f: &mut Frame, area: Rect, s: &Snapshot) {
    let block = panel("GPU, CPU and power");
    let inner = block.inner(area);
    f.render_widget(block, area);
    let y = &s.system;
    let w = (inner.width as usize).saturating_sub(42).clamp(8, 40);
    let row = |name: String, ratio: f32, mhz: u32, watt: Option<f32>, temp: Option<f32>| {
        let p = f64::from(ratio) * 100.0;
        let mut l = vec![Span::raw(format!("{name:<6}"))];
        // A busy chip is normal here, not a warning.
        l.extend(bar(w, &[(p / 100.0, theme::colors().tint)]));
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
    // With a single row left, the chart alone is more useful than its label.
    let label_h = u16::from(chart.height > 1);
    let [label, chart] = Layout::vertical([Constraint::Length(label_h), Constraint::Min(0)]).areas(chart);
    f.render_widget(Line::from(dim("GPU use, 0 to 100%")).right_aligned(), label);
    spark(f, chart, &s.gpu_history, Some(100.0), theme::colors().tint);
}

fn draw_procs(f: &mut Frame, area: Rect, s: &Snapshot) {
    let rows = s.procs.iter().map(|p| {
        let style = if p.is_engine { Style::new().bold() } else { Style::new() };
        Row::new([
            p.name.clone(),
            format!("{:>5.1}%", p.gpu),
            p.cpu.map_or("     -".into(), |c| format!("{c:>5.1}%")),
            p.footprint.map_or("        -".into(), |b| format!("{:>6.1} GiB", b as f64 / GIB)),
        ])
        .style(style)
    });
    let widths = [Constraint::Min(16), Constraint::Length(6), Constraint::Length(6), Constraint::Length(10)];
    let header = Row::new(["process", "   GPU", "   CPU", " RAM priv."]).style(Style::new().fg(theme::secondary()));
    f.render_widget(Table::new(rows, widths).header(header).block(panel("Who is using the GPU")), area);
}

/// A dash when the request was too short to measure.
fn speed(tps: f64, decimals: usize) -> String {
    if tps > 0.0 { format!("{tps:>6.decimals$}") } else { format!("{:>6}", "-") }
}

fn draw_requests(f: &mut Frame, area: Rect, s: &Snapshot) {
    let mut all: Vec<(&str, &Req)> =
        s.engines.iter().flat_map(|e| e.log.done.iter().map(move |r| (e.name.as_str(), r))).collect();
    all.sort_by_key(|(_, r)| std::cmp::Reverse(r.last_ts));
    // A cell that is too narrow would cut numbers and make them wrong: better fewer columns.
    let cols: &[usize] = match area.width {
        98.. => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        74.. => &[0, 2, 3, 5, 6, 7, 8, 9],
        58.. => &[0, 2, 5, 6, 7, 9],
        _ => &[0, 2, 5, 6, 7],
    };
    let pick = |cells: [String; 10]| Row::new(cols.iter().map(|&c| cells[c].clone()).collect::<Vec<_>>());
    let rows = all.iter().take(area.height as usize).map(|(name, r)| {
        let hit = if r.prompt > 0 { r.cached as f64 / r.prompt as f64 * 100.0 } else { 0.0 };
        let stall = if r.stall_secs > 0.0 { duration(r.stall_secs) } else { "-".into() };
        let failed = r.finish.as_deref() == Some("error");
        // Without the result column the color alone would tell an error.
        let start = if failed && !cols.contains(&9) { format!("✖ {}", &clock(r.start_ts)[..5]) } else { clock(r.start_ts) };
        let color = if failed {
            theme::bad()
        } else if r.stall_secs > 0.0 {
            theme::warn()
        } else {
            Color::Reset
        };
        pick([
            start,
            name.to_string(),
            format!("{:>8}", thousands(r.prompt)),
            format!("{hit:>4.0}%"),
            speed(r.prefill_tps, 0),
            format!("{:>8}", thousands(r.generated)),
            speed(r.decode_tps(), 1),
            format!("{stall:>6}"),
            format!("{:>7}", duration(r.total_secs)),
            r.finish.clone().unwrap_or_default(),
        ])
        .style(Style::new().fg(color))
    });
    let widths = cols.iter().map(|&c| Constraint::Length([8, 14, 8, 5, 6, 8, 6, 6, 7, 10][c]));
    let header = pick(
        ["start", "model", "  prompt", "cache", "read/s", "  output", " gen/s", " stall", "   time", "result"]
            .map(Into::into),
    )
    .style(Style::new().fg(theme::secondary()));
    f.render_widget(Table::new(rows, widths).header(header).column_spacing(2).block(panel("Latest requests")), area);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logs::LogState;
    use crate::monitor::Alert;

    fn screen(width: u16, alerts: usize) -> String {
        let mut failed = Req::new("1", 0, 0, 1000);
        failed.finish = Some("error".into());
        let mut log = LogState::default();
        log.done.push_back(failed);
        let engine = EngineView {
            pid: 1,
            kind: Kind::Ds4,
            name: "nano".into(),
            model: "model".into(),
            port: None,
            ctx_max: None,
            has_token_data: true,
            cpu: 0.0,
            gpu: 0.0,
            footprint: 0,
            decode_tps: 0.0,
            stalled_for: None,
            abandoned: false,
            log,
            tps_history: VecDeque::new(),
        };
        let snapshot = Snapshot {
            ts: 0,
            chip: "M".into(),
            gpu_cores: 1,
            alerts: (0..alerts).map(|n| Alert { level: Level::Warn, text: format!("alert {n}") }).collect(),
            engines: vec![engine],
            procs: vec![],
            metal_limit: None,
            system: Default::default(),
            gpu_history: VecDeque::new(),
        };
        let mut t = ratatui::Terminal::new(ratatui::backend::TestBackend::new(width, 44)).unwrap();
        t.draw(|f| draw(f, &snapshot, false)).unwrap();
        t.backend().to_string()
    }

    #[test]
    fn errors_do_not_depend_on_color() {
        for width in [58, 74, 98, 130] {
            assert!(screen(width, 0).contains("error"), "{width}");
        }
        assert!(screen(57, 0).contains("✖ "));
        assert!(!screen(58, 0).contains("✖ "));
    }

    #[test]
    fn hidden_alerts_are_counted() {
        assert!(!screen(120, 5).contains("more") && screen(120, 5).contains("alert 4"));
        let s = screen(120, 7);
        assert!(s.contains("alert 3") && !s.contains("alert 4") && s.contains("+3 more"));
    }

    #[test]
    fn charts_are_labeled() {
        assert!(screen(120, 0).contains("GPU use, 0 to 100%│"));
        assert!(screen(120, 0).contains("peak 0│"));
    }
}
