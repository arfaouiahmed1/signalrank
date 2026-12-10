import { useEffect, useState } from "react"

const API = import.meta.env.VITE_API_URL ?? "/api"
const STAGES = [["bm25", "BM25"], ["dense", "Dense"], ["hybrid", "Fused"], ["hybrid+ce", "Rerank"]]
const METHOD_LABEL = { bm25: "BM25", dense: "Dense", hybrid: "Hybrid", "hybrid+ce": "Hybrid + rerank" }

async function call(path, options) {
  let res
  try {
    res = await fetch(`${API}${path}`, options)
  } catch {
    throw new Error("Cannot reach the API. Start it with make serve, then reload.")
  }
  if (res.status === 429) throw new Error("Too many requests. Wait a minute and try again.")
  const body = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`)
  return body
}

function Trail({ ranks }) {
  const xs = [25, 75, 125, 175]
  const y = (r) => 6 + (Math.min(r, 40) - 1) / 39 * 22
  const pts = STAGES.map(([key], i) => (ranks[key] ? { x: xs[i], y: y(ranks[key]), r: ranks[key] } : null))
  const fused = ranks.hybrid, final = ranks["hybrid+ce"]
  const moved = fused && final ? Math.sign(fused - final) : 0
  const label = STAGES.map(([k, name]) => `${name} ${ranks[k] ?? "outside top 100"}`).join(", ")
  const segs = pts.slice(1).map((p, i) => [pts[i], p, i])
  return (
    <svg className="trail" viewBox="0 0 200 46" role="img" aria-label={label}>
      {segs.filter(([a, b]) => a && b).map(([a, b, i]) => (
        <line key={i} x1={a.x} y1={a.y} x2={b.x} y2={b.y} strokeWidth="2"
          stroke={i === 2 && moved ? (moved > 0 ? "var(--up)" : "var(--down)") : "#9aa5b1"} />
      ))}
      {pts.map((p, i) => p && <circle key={i} cx={p.x} cy={p.y} r="3.5" fill="var(--ink)" />)}
      {pts.map((p, i) => <text key={i} x={xs[i]} y="42">{p ? p.r : "–"}</text>)}
    </svg>
  )
}

function Job({ position, job, ranks }) {
  return (
    <li className="job">
      <span className="pos mono">{position}</span>
      <div>
        <h3>{job.title}</h3>
        <div className="meta">{job.company}, {job.location}{job.remote ? " (remote)" : ""}</div>
        <div className="skills mono">{job.skills.join(", ")}</div>
      </div>
      <Trail ranks={ranks} />
    </li>
  )
}

function Compare({ data }) {
  const [hover, setHover] = useState(null)
  return (
    <div className="compare">
      {STAGES.filter(([k]) => data.methods[k]).map(([k]) => (
        <div key={k}>
          <h3>{METHOD_LABEL[k]}</h3>
          <ol>
            {data.methods[k].map((m, i) => {
              const j = data.jobs[m.id]
              return (
                <li key={m.id} className={hover === m.id ? "hl" : ""} onMouseEnter={() => setHover(m.id)} onMouseLeave={() => setHover(null)}>
                  <span className="n mono">{i + 1}</span>
                  <span>{j.title}<small>{j.company}</small></span>
                </li>
              )
            })}
          </ol>
        </div>
      ))}
    </div>
  )
}

function RankTab() {
  const [cv, setCv] = useState("")
  const [file, setFile] = useState(null)
  const [k, setK] = useState(10)
  const [depth, setDepth] = useState(20)
  const [method, setMethod] = useState("hybrid+ce")
  const [view, setView] = useState("list")
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")

  async function loadExample() {
    try { setCv((await call("/example-cv")).text); setFile(null) } catch (e) { setError(e.message) }
  }
  async function run(e) {
    e.preventDefault()
    setBusy(true); setError("")
    try {
      let out
      if (file) {
        const fd = new FormData()
        fd.append("cv_file", file); fd.append("k", k); fd.append("rerank_depth", depth)
        out = await call("/rank/file", { method: "POST", body: fd })
      } else {
        out = await call("/rank", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ cv_text: cv, k, rerank_depth: depth }) })
      }
      setData(out)
      if (!out.methods[method]) setMethod("hybrid")
    } catch (err) { setError(err.message) }
    setBusy(false)
  }

  const list = data?.methods[method]
  return (
    <div className="layout">
      <aside>
        <form onSubmit={run}>
          <label className="field" htmlFor="cv">CV text</label>
          <textarea id="cv" value={cv} onChange={(e) => { setCv(e.target.value); setFile(null) }}
            placeholder="Paste your CV here, or upload a PDF or text file." />
          <div className="row">
            <button type="button" className="linkbtn" onClick={loadExample}>Use the example CV</button>
            <label className="linkbtn">
              Upload a file
              <input type="file" accept=".pdf,.txt" hidden onChange={(e) => setFile(e.target.files[0] ?? null)} />
            </label>
          </div>
          {file && <p className="hint">Using {file.name}. <button type="button" className="linkbtn" onClick={() => setFile(null)}>Remove</button></p>}
          <div className="row">
            <label>Jobs <select value={k} onChange={(e) => setK(+e.target.value)}>{[5, 10, 20].map((n) => <option key={n}>{n}</option>)}</select></label>
            <label>Rerank depth <select value={depth} onChange={(e) => setDepth(+e.target.value)}>{[20, 50, 100].map((n) => <option key={n}>{n}</option>)}</select></label>
          </div>
          <p className="hint">Deeper reranking reads more candidates and takes longer; the timings appear after each run.</p>
          <div className="row"><button className="primary" disabled={busy || (!cv.trim() && !file)}>{busy ? "Ranking…" : "Rank jobs"}</button></div>
          {error && <div className="error" role="alert">{error}</div>}
        </form>
      </aside>
      <section aria-live="polite">
        {!data ? (
          <div className="empty">Paste a CV and rank it against 2,000 real data job postings. Each job shows its rank after BM25, dense retrieval, rank fusion and the cross-encoder.</div>
        ) : (
          <>
            <div className="bar">
              <div className="seg" role="group" aria-label="Method">
                {Object.keys(METHOD_LABEL).map((m) => (
                  <button key={m} aria-pressed={method === m} disabled={!data.methods[m]} onClick={() => setMethod(m)}>{METHOD_LABEL[m]}</button>
                ))}
              </div>
              <div className="seg" role="group" aria-label="View">
                {["list", "compare"].map((v) => <button key={v} aria-pressed={view === v} onClick={() => setView(v)}>{v === "list" ? "List" : "Compare"}</button>)}
              </div>
            </div>
            <p className="timings mono">
              {Object.entries(data.timings_ms).map(([n, ms]) => `${n} ${ms} ms`).join("   ")}
              {!data.reranker_available && "   (cross-encoder not loaded on this server)"}
            </p>
            {view === "compare" ? <Compare data={data} /> : (
              <>
                <div className="trailhead"><div className="cols">{STAGES.map(([, n]) => <span key={n}>{n}</span>)}</div></div>
                <ol style={{ listStyle: "none", margin: 0, padding: 0 }}>
                  {list.map((m, i) => <Job key={m.id} position={i + 1} job={data.jobs[m.id]} ranks={data.trail[m.id]} />)}
                </ol>
              </>
            )}
          </>
        )}
      </section>
    </div>
  )
}

const f3 = (x) => x.toFixed(3)
const ci = (m, lo, hi) => `${f3(m)} [${f3(lo)}, ${f3(hi)}]`
const sd = (x) => `${x.diff >= 0 ? "+" : "−"}${Math.abs(x.diff).toFixed(3)} [${x.low.toFixed(3)}, ${x.high.toFixed(3)}]`
const diffClass = (x) => (x.low > 0 ? "pos-diff" : x.high < 0 ? "neg-diff" : "")

function Table({ head, rows }) {
  return (
    <div className="tablewrap"><table>
      <thead><tr>{head.map((h) => <th key={h}>{h}</th>)}</tr></thead>
      <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j} className={c?.cls}>{c?.text ?? c}</td>)}</tr>)}</tbody>
    </table></div>
  )
}

function Evidence() {
  const [res, setRes] = useState(null)
  const [error, setError] = useState("")
  useEffect(() => { call("/results").then(setRes).catch((e) => setError(e.message)) }, [])
  if (error) return <div className="error" role="alert">{error}</div>
  if (!res) return <p className="hint">Loading results…</p>

  const methods = [["bm25", "BM25"], ["dense", "MiniLM dense"], ["hybrid", "Hybrid (RRF)"], ["hybrid+ce", "Hybrid + cross-encoder"]]
  const NAMES = { scifact: "SciFact", nfcorpus: "NFCorpus" }
  const beir = res.beir.map((d) => ({ ...d, name: NAMES[d.dataset] ?? d.dataset })).sort((a, b) => (a.dataset === "scifact" ? -1 : b.dataset === "scifact" ? 1 : 0))
  const pairs = [["hybrid-bm25", "Hybrid minus BM25"], ["hybrid-dense", "Hybrid minus dense"], ["dense-bm25", "Dense minus BM25"], ["hybrid+ce-hybrid", "Cross-encoder minus hybrid"]]
  const cv = res.cvjob[0]
  const dirs = cv && [["resume_to_jobs", "Resume to jobs"], ["job_to_resumes", "Job to resumes"]]
  const cpu = res.latency.find((l) => l.manifest.hardware.device === "cpu")
  const gpu = res.latency.find((l) => l.manifest.hardware.device.startsWith("cuda"))
  const stages = cpu && Object.keys(cpu.pipelines)

  return (
    <div className="evidence">
      <h2>Does the pipeline work?</h2>
      <p>The same code runs on two public benchmarks with human relevance judgements. nDCG@10 with a 95% bootstrap interval over queries.</p>
      <Table head={["Method", ...beir.map((d) => `${d.name} (${d.n_queries} queries)`)]}
        rows={methods.map(([k, n]) => [n, ...beir.map((d) => ci(d.summary[k]["ndcg@10"].mean, ...d.summary[k]["ndcg@10"].ci95))])} />
      <Table head={["Paired difference", ...beir.map((d) => d.name)]}
        rows={pairs.map(([p, n]) => [n, ...beir.map((d) => { const x = d.paired_differences[p]["ndcg@10"]; return { text: sd(x), cls: diffClass(x) } })])} />

      {cv && <>
        <h2>CVs and jobs</h2>
        <p>Third-party fit labels, ranking each query's labelled candidates. nDCG@5 against a random order.</p>
        <Table head={["Method", ...dirs.map(([d, n]) => `${n} (${cv[d].n_queries} queries)`)]}
          rows={[["random", "Random order"], ...methods].map(([k, n]) => [n, ...dirs.map(([d]) => { const s = cv[d].summary[k]; return ci(s.mean, s.lo, s.hi) })])} />
      </>}

      {cpu && <>
        <h2>Latency</h2>
        <p>Milliseconds per query on the SciFact corpus, models already loaded.</p>
        <Table head={["Stage", "CPU p50", "CPU p95", ...(gpu ? ["GPU p50", "GPU p95"] : [])]}
          rows={stages.map((s) => [s, Math.round(cpu.pipelines[s].p50_ms), Math.round(cpu.pipelines[s].p95_ms),
            ...(gpu ? [Math.round(gpu.pipelines[s].p50_ms), Math.round(gpu.pipelines[s].p95_ms)] : [])])} />
      </>}

      <h2>Limits</h2>
      <ul>
        <li>The fit labels have no documented procedure and are noisy.</li>
        <li>Pools are small, so the study tests ordering among labelled candidates, not search over a whole job board.</li>
        <li>The demo corpus has no job descriptions, only titles, companies and extracted skills.</li>
      </ul>
    </div>
  )
}

export default function App() {
  const [tab, setTab] = useState("rank")
  return (
    <div className="shell">
      <header className="top">
        <span className="wordmark">SignalRank</span>
        <nav aria-label="Sections">
          <button aria-current={tab === "rank" ? "page" : undefined} onClick={() => setTab("rank")}>Rank</button>
          <button aria-current={tab === "evidence" ? "page" : undefined} onClick={() => setTab("evidence")}>Evidence</button>
        </nav>
      </header>
      <p className="lede">Rank jobs against a CV, and see where BM25, embeddings, rank fusion and a cross-encoder each move every job.</p>
      <main>{tab === "rank" ? <RankTab /> : <Evidence />}</main>
    </div>
  )
}
