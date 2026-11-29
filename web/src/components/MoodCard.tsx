import { useEffect, useMemo, useState } from "react";
import { scaleLinear } from "d3-scale";
import { line } from "d3-shape";
import { CircleCheck, CircleX } from "lucide-react";
import { getMood, type Mood } from "../api";
import { fmtIsoDay } from "../format";
import { Term } from "./Term";
import { useWidth } from "./useWidth";

const pct = (v: number, d = 1) => `${Math.abs(v * 100).toFixed(d)}%`;
const lvl = (v: number) => v.toLocaleString("en-US", { maximumFractionDigits: 0 });
const ago = (iso: string) => {
  const h = Math.max(1, Math.round((Date.now() - Date.parse(iso)) / 3.6e6));
  return h < 24 ? `${h} h ago` : `${Math.round(h / 24)} d ago`;
};

/** Was the market's latest big move real, or noise? Four independent checks in plain language. */
export function MoodCard() {
  const [m, setM] = useState<Mood | null>(null);
  useEffect(() => {
    let on = true;
    getMood().then((x) => on && setM(x)).catch((e) => on && setM({ status: "error", message: e.message } as Mood));
    return () => { on = false; };
  }, []);

  if (!m) return <section className="card"><div className="skeleton" style={{ height: 220 }} aria-label="Checking the latest market move" /></section>;
  if (m.status === "error") return <section className="card"><p className="err" role="alert">{m.message}</p></section>;
  const mv = m.move;
  const fall = mv ? mv.move < 0 : false;
  return (
    <section className="card mood" aria-labelledby="mood-h">
      <h2 id="mood-h" className="takeaway">
        {mv ? `${m.verdict.label}: the S&P 500 ${fall ? "fell" : "rose"} ${pct(mv.move)} in ${mv.days} trading days`
            + (m.checks.size ? `, ${Math.abs(m.checks.size.z).toFixed(1)} times a normal swing` : "") : m.verdict.label}
      </h2>
      <p className="card-sub">
        {mv ? <>From its {fmtIsoDay(mv.start)} {fall ? "high" : "low"} ({lvl(mv.start_level)}) to its {fmtIsoDay(mv.end)} {fall ? "low" : "high"} ({lvl(mv.end_level)});
          it has moved {mv.since_end >= 0 ? "up" : "down"} {pct(mv.since_end)} since. {m.verdict.text} Each check below uses different data.</>
          : m.verdict.text}
      </p>
      {mv && m.history && <MoveChart m={m} />}
      {mv && (
        <div className="mood-checks">
          {m.checks.size && <Check ok={m.checks.size.passes} q="Was it bigger than the market's normal swings?"
            a={`${m.checks.size.passes ? "Yes" : "No"}: ${Math.abs(m.checks.size.z).toFixed(1)}× a normal ${mv.days}-day move`}
            why={<>A normal {mv.days}-day swing was about ±{pct(m.checks.size.normal_swing)}, judged from the weeks before. A {fall ? "fall" : "rise"} this large happened
              in {pct(m.checks.size.frequency)} of {mv.days}-day periods since 1990.</>} src="S&P 500 daily closes since 1990" />}
          {m.checks.breadth && m.checks.breadth.same_direction != null && <Check ok={m.checks.breadth.passes} q={`Did most stocks ${fall ? "fall" : "rise"}, or just a few?`}
            a={`${Math.round(m.checks.breadth.same_direction * m.checks.breadth.n)} of ${m.checks.breadth.n} ${fall ? "fell" : "rose"}`}
            why={<>The typical stock moved {m.checks.breadth.median_move != null ? `${m.checks.breadth.median_move < 0 ? "−" : "+"}${pct(m.checks.breadth.median_move)}` : "—"} over the same days.
              {m.checks.breadth.passes ? " That's broad: the move wasn't a few big names." : " That's narrow: a minority of names drove it."} Today {pct(m.checks.breadth.above_50d_now, 0)} are back above
              their 50-day average.</>} src="The 100 major US stocks and funds in the daily scan" />}
          {m.checks.fear && <Check ok={m.checks.fear.passes} q="Did investors get scared?"
            a={`${m.checks.fear.passes ? "Yes" : "Not much"}: the VIX hit ${m.checks.fear.peak.toFixed(1)}`}
            why={<>The <Term k="vix">VIX</Term>, the market's fear gauge, rose from {m.checks.fear.before.toFixed(1)}, higher than on {pct(m.checks.fear.peak_pct, 0)} of days since 1990.
              It's {m.checks.fear.now.toFixed(1)} now.</>} src="CBOE Volatility Index since 1990" />}
          {m.checks.news && <Check ok={m.checks.news.passes} q="Did the news turn negative?"
            a={m.checks.news.passes ? "Yes: the news tone turned" : fall ? "No: economic news stayed upbeat" : "No: the news tone didn't turn"}
            why={<>The San Francisco Fed's sentiment index, which scores economic articles in 24 major newspapers, moved
              {" "}{m.checks.news.change_since_move >= 0 ? "+" : "−"}{Math.abs(m.checks.news.change_since_move).toFixed(3)} over the move (a normal month varies about ±0.09) and sits
              above {pct(m.checks.news.percentile, 0)} of readings since 1980.{!m.checks.news.passes && fall ? " So this was a market selloff, not a reaction to bad economic news." : ""}</>}
            src={`FRBSF Daily News Sentiment Index, through ${fmtIsoDay(m.checks.news.latest_date)} (published weekly)`} />}
        </div>
      )}
      {m.checks.news?.headlines && m.checks.news.headlines.n > 0 && <Headlines h={m.checks.news.headlines} />}
      <p className="help mood-limits">
        <strong>What this can't tell you:</strong> whether the market falls further or recovers. It describes what already happened. When LevelEdge tested news
        sentiment and other warning signs as ways to time the market, they failed (see Research).
      </p>
    </section>
  );
}

function Check({ ok, q, a, why, src }: { ok: boolean; q: string; a: string; why: React.ReactNode; src: string }) {
  const Icon = ok ? CircleCheck : CircleX;
  return (
    <div className="mood-check" data-ok={ok}>
      <p className="mood-q">{q}</p>
      <p className="mood-a"><Icon size={18} aria-hidden="true" /><span>{a}</span><span className="visually-hidden">{ok ? " (confirms the move)" : " (does not confirm)"}</span></p>
      <p className="mood-why">{why}</p>
      <p className="mood-src">{src}</p>
    </div>
  );
}

function Headlines({ h }: { h: NonNullable<NonNullable<Mood["checks"]["news"]>["headlines"]> }) {
  return (
    <details className="disclosure mood-heads">
      <summary>Today's market headlines, scored ({h.negative} negative, {h.positive} positive, {h.neutral} neutral)</summary>
      <ul>
        {h.items.map((it) => (
          <li key={it.title}>
            <span className="tone" data-tone={it.tone}>{it.tone}</span>
            <span className="t">{it.title}</span>
            <span className="move">{it.source}{it.published ? ` · ${ago(it.published)}` : ""}</span>
          </li>
        ))}
      </ul>
      <p className="help">Shown for context, not counted in the verdict: one headline is noise. {h.n} of the {h.scanned} most recent headlines on the major index funds were
        market news; personal-finance stories are left out. Tone is scored by VADER, a standard sentiment model, with market words like “plunge” and “rally” added.</p>
    </details>
  );
}

function MoveChart({ m }: { m: Mood }) {
  const [ref, width] = useWidth<HTMLDivElement>(600);
  const h = 150, mg = { t: 18, r: 12, b: 22, l: 44 };
  const data = m.history!;
  const iw = Math.max(10, width - mg.l - mg.r), ih = h - mg.t - mg.b;
  const x = scaleLinear().domain([0, data.length - 1]).range([0, iw]);
  const ys = data.map((d) => d.close);
  const y = scaleLinear().domain([Math.min(...ys), Math.max(...ys)]).range([ih, 0]).nice(4);
  const i0 = data.findIndex((d) => d.date === m.move!.start), i1 = data.findIndex((d) => d.date === m.move!.end);
  const path = useMemo(() => line<{ close: number }>().x((_, i) => x(i)).y((d) => y(d.close))(data) ?? "", [data, x, y]);
  return (
    <div ref={ref}>
      <svg className="chart" width={width} height={h} role="img"
           aria-label={`S&P 500 over the past three months, with the move from ${m.move!.start} to ${m.move!.end} shaded.`}>
        <g transform={`translate(${mg.l},${mg.t})`}>
          {y.ticks(4).map((t) => (
            <g key={t} transform={`translate(0,${y(t)})`}><line className="gridline" x1={0} x2={iw} /><text x={-8} dy="0.32em" textAnchor="end">{lvl(t)}</text></g>
          ))}
          {i0 >= 0 && i1 >= 0 && <rect x={x(i0)} width={x(i1) - x(i0)} y={0} height={ih} className="mood-shade" />}
          <path d={path} fill="none" stroke="var(--price-line)" strokeWidth={1.5} />
          {[i0, i1].filter((i) => i >= 0).map((i, k) => (
            <g key={i}>
              <circle cx={x(i)} cy={y(data[i].close)} r={4} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
              <text x={x(i)} y={y(data[i].close) + (k === 0 ? -9 : 16)} textAnchor="middle" className="label-mid">{fmtIsoDay(data[i].date).replace(/^\w+, /, "")}</text>
            </g>
          ))}
          <text x={0} y={ih + 16}>{fmtIsoDay(data[0].date).replace(/^\w+, /, "")}</text>
          <text x={iw} y={ih + 16} textAnchor="end">Today</text>
        </g>
      </svg>
    </div>
  );
}
