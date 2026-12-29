import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/400-italic.css";
import "@fontsource/newsreader/600.css";
import { StrictMode, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { angle, ends, headline, WORD, type Paper, type Result } from "./scale.ts";
import "./style.css";

interface Metrics {
  dev_claims: number;
  answerable: number;
  retrieval: { mode: string; top1: number; top3: number; top10: number }[];
  verdict_right: number;
  verdict_guess_most_common: number;
}

const MODES = [
  ["keywords", "Keywords"],
  ["meaning", "Meaning"],
  ["both", "Both"],
] as const;

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    const detail = await response.json().catch(() => null);
    throw new Error(typeof detail?.detail === "string" ? detail.detail : "Could not check that claim. Try again.");
  }
  return response.json();
}

function Card({ paper, open, onOpen, delay }: { paper: Paper; open: boolean; onOpen: () => void; delay: number }) {
  const weight = Math.max(paper.supports, paper.refutes);
  return (
    <button className={`card ${paper.label.toLowerCase()} ${open ? "open" : ""}`} style={{ animationDelay: `${delay}ms` }} onClick={onOpen}>
      <span className="title">{paper.title}</span>
      {paper.label !== "NOINFO" && <span className="weight">{Math.round(weight * 100)}% sure</span>}
    </button>
  );
}

function Balance({ result, openId, onOpen }: { result: Result | null; openId: number | null; onOpen: (id: number) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(900);
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, []);

  const narrow = width < 560;
  const panWidth = Math.min(width * 0.47, 280);
  const half = (width - panWidth) / 2;
  const pivot = { x: width / 2, y: 92 };
  const drop = narrow ? 190 : 210;
  const tip = result ? angle(result.tilt) : 0;
  const points = ends(tip, pivot.x, pivot.y, half);
  const height = pivot.y + drop + 100;

  const pan = (side: "left" | "right") => {
    const label = side === "left" ? "CONTRADICT" : "SUPPORT";
    const cards = result?.papers.filter((p) => p.label === label) ?? [];
    const top = points[side].y;
    return (
      <div className="hanger" style={{ width: panWidth, height: drop, transform: `translate(${points[side].x - panWidth / 2}px, ${top}px)` }}>
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden>
          <path d="M50 0 L4 98 M50 0 L96 98" />
        </svg>
        <div className="load">
          {cards.map((p, i) => (
            <Card key={`${result!.claim}-${result!.mode}-${p.id}`} paper={p} open={openId === p.id} onOpen={() => onOpen(p.id)} delay={i * 220} />
          ))}
        </div>
        <div className="dish" />
        <div className="side">{side === "left" ? "Refutes" : "Supports"}</div>
      </div>
    );
  };

  return (
    <div className="balance" ref={box} style={{ height }}>
      <div className="column" style={{ left: pivot.x - 6, top: pivot.y, height: height - pivot.y - 14 }} />
      <div className="foot" style={{ left: pivot.x - 90, top: height - 18 }} />
      <div className="beam" style={{ left: pivot.x - half, top: pivot.y - 4, width: half * 2, transform: `rotate(${tip}deg)` }} />
      <div className="pivot" style={{ left: pivot.x - 13, top: pivot.y - 13 }} />
      {pan("left")}
      {pan("right")}
    </div>
  );
}

function Reading({ paper }: { paper: Paper }) {
  return (
    <article className="reading">
      <p className="stamp">{paper.label === "NOINFO" ? "Read, but takes no side" : paper.label === "SUPPORT" ? "Supports the claim" : "Refutes the claim"}</p>
      <h2>{paper.title}</h2>
      <p>
        {paper.sentences.map((s, i) =>
          i === paper.sentence ? (
            <mark key={i} className={paper.label.toLowerCase()}>
              {s}{" "}
            </mark>
          ) : (
            <span key={i}>{s} </span>
          ),
        )}
      </p>
      <p className="ref">SciFact corpus abstract {paper.id}</p>
    </article>
  );
}

function App() {
  const [claim, setClaim] = useState("");
  const [mode, setMode] = useState<string>("both");
  const [result, setResult] = useState<Result | null>(null);
  const [openId, setOpenId] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [examples, setExamples] = useState<string[]>([]);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const latest = useRef(0);

  async function weigh(text: string, how: string) {
    const ticket = ++latest.current;
    setBusy(true);
    setError("");
    try {
      const next = await call<Result>("/api/check", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ claim: text, mode: how }) });
      if (ticket !== latest.current) return;
      setResult(next);
      const first = next.papers.find((p) => p.label !== "NOINFO") ?? next.papers[0];
      setOpenId(first?.id ?? null);
    } catch (e) {
      if (ticket === latest.current) {
        setError((e as Error).message);
        setResult(null);
      }
    } finally {
      if (ticket === latest.current) setBusy(false);
    }
  }

  function pick(text: string) {
    setClaim(text);
    void weigh(text, mode);
  }

  useEffect(() => {
    call<string[]>("/api/examples").then((list) => {
      setExamples(list);
      if (list.length) pick(list[0]);
    });
    call<Metrics>("/api/metrics").then(setMetrics);
  }, []);

  const open = result?.papers.find((p) => p.id === openId);
  const aside = result?.papers.filter((p) => p.label === "NOINFO") ?? [];

  return (
    <main>
      <header>
        <h1>ClaimCheck</h1>
        <p>Put a biomedical claim on the scale. It finds research abstracts, reads them, and shows which way they pull.</p>
      </header>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void weigh(claim, mode);
        }}
      >
        <input value={claim} onChange={(e) => setClaim(e.target.value)} maxLength={300} placeholder="Type a claim, for example: Vitamin D supplements prevent fractures." aria-label="Claim to check" />
        <button disabled={busy}>{busy ? "Reading" : "Weigh it"}</button>
      </form>
      <div className="controls">
        <div className="modes" role="group" aria-label="Search method">
          <span>Find papers by</span>
          {MODES.map(([key, name]) => (
            <button
              key={key}
              type="button"
              aria-pressed={mode === key}
              onClick={() => {
                setMode(key);
                if (claim.trim()) void weigh(claim, key);
              }}
            >
              {name}
            </button>
          ))}
        </div>
      </div>
      <div className="examples">
        {examples.map((x) => (
          <button key={x} onClick={() => pick(x)} aria-pressed={result?.claim === x}>
            {x}
          </button>
        ))}
      </div>

      {error && <p className="error">{error}</p>}
      <section className={busy ? "verdict busy" : "verdict"} aria-live="polite">
        <h2>{result ? headline(result) : " "}</h2>
        {result?.experts && (
          <p>
            SciFact's human readers marked this claim <b>{WORD[result.experts]}</b>.{" "}
            {result.experts === result.verdict ? "The scale agrees." : "The scale got this one differently."}
          </p>
        )}
      </section>

      <Balance result={result} openId={openId} onOpen={setOpenId} />

      {aside.length > 0 && (
        <div className="aside">
          <span>Set aside, no side taken</span>
          {aside.map((p) => (
            <Card key={p.id} paper={p} open={openId === p.id} onOpen={() => setOpenId(p.id)} delay={0} />
          ))}
        </div>
      )}
      {open && <Reading paper={open} />}

      {metrics && (
        <footer>
          <h3>How far to trust it</h3>
          <p>
            On {metrics.dev_claims} claims it did not train on, the scale matched the human answer {metrics.verdict_right} times. Always answering
            the most common label would score {metrics.verdict_guess_most_common}. Treat it as a reading aid, not a ruling, and not as medical advice.
          </p>
          <table>
            <thead>
              <tr>
                <th>Share of claims where a right paper is in the</th>
                <th>top 1</th>
                <th>top 3</th>
                <th>top 10</th>
              </tr>
            </thead>
            <tbody>
              {metrics.retrieval.map((r) => (
                <tr key={r.mode}>
                  <td>{MODES.find((m) => m[0] === r.mode)?.[1]} search</td>
                  {[r.top1, r.top3, r.top10].map((v, i) => (
                    <td key={i}>{Math.round(v * 100)}%</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </footer>
      )}
    </main>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
