import { useState } from "react"
import example from "./example-run.json"
import { summary as scifact } from "../../artifacts/beir_scifact.json"
import { summary as nfcorpus } from "../../artifacts/beir_nfcorpus.json"

const API = import.meta.env.VITE_API_URL ?? "/api"
// The online copy has no API, so it shows the saved run of the example CV.
const DEMO = import.meta.env.VITE_DEMO === "1"
// Set by the Pages workflow; without it the page names the README instead of linking it.
const REPO = import.meta.env.VITE_REPO_URL
const STEPS = [["bm25", "Keyword search (BM25)"], ["dense", "Embedding search"], ["hybrid", "Both combined"], ["hybrid+ce", "Combined, then reranked"]]
const SETS = [["SciFact", scifact], ["NFCorpus", nfcorpus]]

async function call(path, options) {
  let res
  try {
    res = await fetch(`${API}${path}`, options)
  } catch {
    throw new Error("Cannot reach the API. Start it with make serve, then try again.")
  }
  if (res.status === 429) throw new Error("Too many requests. Wait a minute and try again.")
  const body = await res.json().catch(() => null)
  if (!res.ok || !body) throw new Error(typeof body?.detail === "string" ? body.detail : `Request failed (${res.status}). Is the API running?`)
  return body
}

function Jobs({ jobs }) {
  return (
    <ol className="jobs">
      {jobs.map((job) => (
        <li key={job.id}>
          <h3>{job.title}</h3>
          <div className="meta">{job.company}, {job.location}{job.remote ? " (remote)" : ""}</div>
          <div className="skills">{job.skills.join(", ")}</div>
        </li>
      ))}
    </ol>
  )
}

function Chart() {
  return (
    <section className="chart">
      <h2>Does each step help?</h2>
      <p>Ranking quality (nDCG@10, 1 is perfect) on two public test sets. Combining the two searches helped on both. Reranking helped on one.</p>
      <div className="sets">
        {SETS.map(([name, summary]) => (
          <figure key={name}>
            <figcaption>{name}</figcaption>
            {STEPS.map(([key, label]) => {
              const score = summary[key]["ndcg@10"].mean
              return (
                <div className="barrow" key={key}>
                  <span>{label}</span>
                  <span className="track"><span style={{ width: `${score * 100}%` }} /></span>
                  <span className="score">{score.toFixed(2)}</span>
                </div>
              )
            })}
          </figure>
        ))}
      </div>
      <p>{REPO ? <a href={`${REPO}#results`}>Confidence intervals, the CV study and latency are in the README.</a> : "Confidence intervals, the CV study and latency are in the README."}</p>
    </section>
  )
}

export default function App() {
  const [cv, setCv] = useState(DEMO ? example.cv : "")
  const [jobs, setJobs] = useState(DEMO ? example.jobs : null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")

  async function useExample() {
    setError("")
    try { setCv((await call("/example-cv")).text) } catch (e) { setError(e.message) }
  }

  async function rank(e) {
    e.preventDefault()
    setBusy(true); setError("")
    try {
      const out = await call("/rank", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ cv_text: cv }) })
      setJobs((out.methods["hybrid+ce"] ?? out.methods.hybrid).map((r) => out.jobs[r.id]))
    } catch (err) { setError(err.message) }
    setBusy(false)
  }

  return (
    <main className="shell">
      <h1>SignalRank</h1>
      <p className="lede">Paste a CV and get the closest of 2,000 real data job postings.</p>
      <div className="layout">
        <form onSubmit={rank}>
          <label htmlFor="cv">{DEMO ? "Example CV" : "Your CV"}</label>
          <textarea id="cv" value={cv} readOnly={DEMO} onChange={(e) => setCv(e.target.value)} placeholder="Paste your CV here." />
          {DEMO ? (
            <p className="hint">This online copy shows a saved run of the example. To rank your own CV, {REPO ? <a href={`${REPO}#run-the-app`}>run it on your machine</a> : "run it on your machine"}.</p>
          ) : (
            <div className="row">
              <button className="primary" disabled={busy || cv.trim().length < 20}>{busy ? "Ranking…" : "Rank jobs"}</button>
              <button type="button" className="linkbtn" onClick={useExample}>Use the example CV</button>
            </div>
          )}
          {error && <p className="error" role="alert">{error}</p>}
        </form>
        <section aria-live="polite">
          <h2>Closest jobs</h2>
          {jobs ? <Jobs jobs={jobs} /> : <p className="hint">Your ten closest jobs will appear here.</p>}
        </section>
      </div>
      <Chart />
    </main>
  )
}
