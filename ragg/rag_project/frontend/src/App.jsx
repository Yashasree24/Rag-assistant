import { useEffect, useRef, useState } from 'react'
import {
  Activity, ArrowDown, ArrowRight, ArrowUpRight, BookOpen, Check, CheckCircle2,
  ChevronDown, CircleHelp, Clock3, Database, FileText, Fingerprint, FolderOpen,
  Gauge, Layers3, LoaderCircle, MessageSquareText, Plus, Search, Send, ShieldCheck,
  Sparkles, Upload, X,
} from 'lucide-react'

const methods = [
  { value: 'hybrid_weighted', label: 'Hybrid weighted', hint: 'Balanced semantic + keyword search' },
  { value: 'hybrid_rrf', label: 'Hybrid RRF', hint: 'Reciprocal rank fusion' },
  { value: 'semantic', label: 'Semantic', hint: 'Meaning-based vector search' },
  { value: 'bm25', label: 'BM25', hint: 'Keyword-based search' },
]

async function api(path, options = {}) {
  const response = await fetch(`/api${path}`, options)
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`
    try {
      const body = await response.json()
      detail = body.detail || detail
    } catch { /* keep HTTP status */ }
    throw new Error(detail)
  }
  return response.json()
}

function formatNumber(value) {
  return Number(value || 0).toLocaleString()
}

function App() {
  const [stats, setStats] = useState(null)
  const [apiOnline, setApiOnline] = useState(false)
  const [pdfs, setPdfs] = useState([])
  const [scope, setScope] = useState('dataset')
  const [selectedPdfIds, setSelectedPdfIds] = useState([])
  const [method, setMethod] = useState('hybrid_weighted')
  const [topK, setTopK] = useState(10)
  const [question, setQuestion] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState('')
  const [activeTab, setActiveTab] = useState('')
  const [showSettings, setShowSettings] = useState(false)
  const fileRef = useRef(null)

  async function refreshData() {
    try {
      const [nextStats, pdfData] = await Promise.all([api('/stats'), api('/pdfs')])
      setStats(nextStats)
      setPdfs(pdfData.pdfs || [])
      setApiOnline(true)
      setSelectedPdfIds((current) => {
        const validIds = current.filter((id) => pdfData.pdfs?.some((pdf) => pdf.pdf_id === id))
        return validIds.length ? validIds : (pdfData.pdfs?.[0] ? [pdfData.pdfs[0].pdf_id] : [])
      })
    } catch {
      setStats(null)
      setApiOnline(false)
    }
  }

  useEffect(() => { refreshData() }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const retrievalNames = Object.keys(result?.retrieval || {})
  const selectedTab = retrievalNames.includes(activeTab) ? activeTab : (retrievalNames[0] || '')
  const retrievalRows = result?.retrieval?.[selectedTab] || []

  async function submitQuestion(event) {
    event?.preventDefault()
    if (!question.trim() || loading || (scope === 'pdf' && !selectedPdfIds.length)) return
    setLoading(true)
    setError('')
    try {
      const response = await api('/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: question.trim(),
          retrieval_method: method,
          top_k: Number(topK),
          pdf_ids: scope === 'pdf' ? selectedPdfIds : null,
        }),
      })
      setResult(response)
      setActiveTab(Object.keys(response.retrieval || {})[0] || '')
      refreshData()
    } catch (requestError) {
      setError(requestError.message || 'Something went wrong while querying the knowledge base.')
    } finally {
      setLoading(false)
    }
  }

  async function uploadPdfs(files) {
    if (!files?.length) return
    setUploading(true)
    setError('')
    const uploadedIds = []
    const failures = []
    try {
      for (const file of files) {
        const form = new FormData()
        form.append('file', file)
        try {
          const manifest = await api('/upload/pdf', { method: 'POST', body: form })
          uploadedIds.push(manifest.pdf_id)
        } catch (requestError) {
          failures.push(`${file.name}: ${requestError.message}`)
        }
      }
      const pdfData = await api('/pdfs')
      setPdfs(pdfData.pdfs || [])
      if (uploadedIds.length) setSelectedPdfIds(uploadedIds)
      setScope('pdf')
      setResult(null)
      if (failures.length) setError(`Could not add ${failures.length} file${failures.length === 1 ? '' : 's'}. ${failures.join(' · ')}`)
    } catch (requestError) {
      setError(requestError.message || 'Could not refresh the uploaded PDF list.')
    } finally {
      setUploading(false)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  const togglePdfSelection = (id) => setSelectedPdfIds((current) => current.includes(id)
    ? current.filter((selectedId) => selectedId !== id)
    : [...current, id])
  const canAsk = question.trim() && !loading && (scope === 'dataset' || selectedPdfIds.length > 0)

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#top" aria-label="Grounded home">
          <span className="brand-mark"><Fingerprint size={21} strokeWidth={2.2} /></span>
          <span className="brand-name">grounded<span className="brand-period">.</span></span>
        </a>

        <div className="workspace-label">WORKSPACE</div>
        <button className="workspace-picker">
          <span className="workspace-avatar"><Layers3 size={16} /></span>
          <span className="workspace-copy"><strong>Knowledge base</strong><small>Personal workspace</small></span>
          <ChevronDown size={15} className="muted-icon" />
        </button>

        <div className="side-section-title">YOUR LIBRARY</div>
        <button className={`nav-item ${scope === 'dataset' ? 'selected' : ''}`} onClick={() => setScope('dataset')}>
          <Database size={17} /><span>Evaluation dataset</span><span className="nav-dot" />
        </button>
        <button className={`nav-item ${scope === 'pdf' ? 'selected' : ''}`} onClick={() => setScope('pdf')}>
          <FolderOpen size={17} /><span>My documents</span><span className="nav-count">{pdfs.length}</span>
        </button>

        <div className="sidebar-divider" />
        <div className="side-section-title source-title">SOURCES <span>{pdfs.length}</span></div>
        <div className="source-list">
          {pdfs.slice(0, 4).map((pdf) => (
            <button key={pdf.pdf_id} className={`source-item ${selectedPdfIds.includes(pdf.pdf_id) && scope === 'pdf' ? 'active' : ''}`} onClick={() => { setSelectedPdfIds([pdf.pdf_id]); setScope('pdf') }} title={pdf.filename}>
              <FileText size={15} /><span>{pdf.filename}</span>
            </button>
          ))}
          {!pdfs.length && <p className="empty-sources">Your uploaded PDFs will appear here.</p>}
        </div>
        <button className="add-source" onClick={() => fileRef.current?.click()} disabled={uploading}>
          {uploading ? <LoaderCircle size={15} className="spin" /> : <Plus size={15} />} Add a source
        </button>

        <div className="sidebar-bottom">
          <div className="status-card">
            <span className="status-icon"><ShieldCheck size={17} /></span>
            <div><strong>Grounded by design</strong><p>Answers are checked against your sources.</p></div>
          </div>
          <div className="profile-row"><div className="profile-avatar">G</div><div><strong>Guest workspace</strong><small>Local instance</small></div><CircleHelp size={17} className="muted-icon profile-help" /></div>
        </div>
      </aside>

      <main className="main-area" id="top">
        <header className="topbar">
          <div className="breadcrumbs"><span>Workspace</span><ArrowRight size={13} /><strong>{scope === 'pdf' ? 'My documents' : 'Evaluation dataset'}</strong></div>
          <div className="topbar-right"><span className={`api-status ${apiOnline ? '' : 'offline'}`}><i /> API {apiOnline ? 'connected' : 'unavailable'}</span><button className="icon-button" title="Open settings" onClick={() => setShowSettings(!showSettings)}><Activity size={17} /></button></div>
        </header>

        <div className="content-wrap">
          <section className="welcome-row">
            <div>
              <div className="eyebrow"><Sparkles size={14} /> RETRIEVAL WORKSPACE</div>
              <h1>Ask your knowledge base<span>.</span></h1>
              <p className="intro">Find clear answers, backed by sources you can verify.</p>
            </div>
            <button className="quiet-button" onClick={() => { setQuestion(''); setResult(null); setError('') }}><Plus size={16} /> New question</button>
          </section>

          <section className="stats-grid" aria-label="Knowledge base statistics">
            <StatCard icon={<Database size={17} />} label="Documents" value={stats ? formatNumber(stats.documents) : '—'} detail="in your knowledge base" tone="mint" />
            <StatCard icon={<Layers3 size={17} />} label="Evidence chunks" value={stats ? formatNumber(stats.chunks) : '—'} detail="ready to retrieve" tone="lavender" />
            <StatCard icon={<MessageSquareText size={17} />} label="Questions asked" value={stats ? formatNumber(stats.queries) : '—'} detail="across all sessions" tone="peach" />
            <StatCard icon={<ShieldCheck size={17} />} label="Citations checked" value={stats ? formatNumber(stats.citations) : '—'} detail="for answer grounding" tone="blue" />
          </section>

          <section className="ask-card">
            <div className="ask-card-head">
              <div className="ask-heading"><span className="ask-icon"><Search size={19} /></span><div><h2>Ask a question</h2><p>Answers are generated only when there is enough evidence.</p></div></div>
              <button className={`settings-toggle ${showSettings ? 'on' : ''}`} onClick={() => setShowSettings(!showSettings)}><Gauge size={15} /> Search settings <ChevronDown size={14} /></button>
            </div>

            <div className="source-switch" role="tablist" aria-label="Knowledge source">
              <button role="tab" aria-selected={scope === 'dataset'} className={scope === 'dataset' ? 'active' : ''} onClick={() => setScope('dataset')}><Database size={15} /> Evaluation dataset</button>
              <button role="tab" aria-selected={scope === 'pdf'} className={scope === 'pdf' ? 'active' : ''} onClick={() => setScope('pdf')}><FileText size={15} /> Uploaded PDF</button>
            </div>

            {scope === 'pdf' && <div className="pdf-source-row">
              <div className="pdf-picker-heading"><div><strong>Analyze across documents</strong><span>Select one or more indexed PDFs to search together.</span></div><div className="pdf-picker-actions"><button onClick={() => setSelectedPdfIds(pdfs.map((pdf) => pdf.pdf_id))} disabled={!pdfs.length}>Select all</button><button onClick={() => setSelectedPdfIds([])} disabled={!selectedPdfIds.length}>Clear</button></div></div>
              {pdfs.length ? <div className="pdf-checklist">{pdfs.map((pdf) => <label key={pdf.pdf_id} className={`pdf-choice ${selectedPdfIds.includes(pdf.pdf_id) ? 'checked' : ''}`}><input type="checkbox" checked={selectedPdfIds.includes(pdf.pdf_id)} onChange={() => togglePdfSelection(pdf.pdf_id)} /><FileText size={15} /><span className="pdf-choice-copy"><strong title={pdf.filename}>{pdf.filename}</strong><small>{pdf.pages_with_text} pages · {pdf.chunks} chunks</small></span></label>)}</div> : <div className="no-pdfs">No PDFs indexed yet. Add PDFs to ask questions across them.</div>}
              <div className="pdf-picker-footer"><span>{selectedPdfIds.length} of {pdfs.length} documents selected</span><button className="upload-button" onClick={() => fileRef.current?.click()} disabled={uploading}>{uploading ? <LoaderCircle size={15} className="spin" /> : <Upload size={15} />}{uploading ? 'Indexing PDFs…' : 'Add PDF files'}</button></div>
            </div>}

            {showSettings && <div className="settings-panel">
              <label className="setting-field"><span>Retrieval method</span><select value={method} onChange={(event) => setMethod(event.target.value)}>{methods.map((item) => <option key={item.value} value={item.value}>{item.label} — {item.hint}</option>)}</select></label>
              <label className="setting-field topk-field"><span>Results to retrieve <b>{topK}</b></span><input type="range" min="1" max="20" value={topK} onChange={(event) => setTopK(event.target.value)} /></label>
            </div>}

            <form className="question-form" onSubmit={submitQuestion}>
              <textarea value={question} onChange={(event) => setQuestion(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); submitQuestion() } }} placeholder="Ask anything about your sources…" rows={2} aria-label="Your question" />
              <div className="question-form-bottom"><span><kbd>↵</kbd> to ask <span className="hint-separator">·</span> <kbd>shift ↵</kbd> for a new line</span><button className="ask-button" type="submit" disabled={!canAsk}>{loading ? <><LoaderCircle size={16} className="spin" /> Finding answer</> : <>Ask question <ArrowUpRight size={16} /></>}</button></div>
            </form>
            <input ref={fileRef} className="hidden-input" type="file" accept="application/pdf,.pdf" multiple onChange={(event) => uploadPdfs(Array.from(event.target.files || []))} />
          </section>

          {error && <div className="error-banner"><X size={17} /><span>{error}</span><button onClick={() => setError('')} aria-label="Dismiss error"><X size={15} /></button></div>}

          {!result && !loading && <section className="suggestion-row"><span className="suggestion-label"><Sparkles size={14} /> TRY ASKING</span><button onClick={() => setQuestion('What are the main findings in the documents?')}>What are the main findings? <ArrowUpRight size={13} /></button><button onClick={() => setQuestion('What evidence supports the key conclusions?')}>What evidence supports the conclusions? <ArrowUpRight size={13} /></button></section>}

          {loading && <div className="loading-panel"><div className="loader-orbit"><Search size={21} /></div><strong>Following the evidence</strong><span>Retrieving relevant passages and checking the answer…</span></div>}

          {result && <AnswerPanel result={result} activeTab={selectedTab} setActiveTab={setActiveTab} retrievalRows={retrievalRows} />}
          <footer className="footer-note"><span><ShieldCheck size={14} /> Every answer is grounded in retrieved evidence.</span><span>Built for transparent AI <span className="footer-sparkle">✳</span></span></footer>
        </div>
      </main>
    </div>
  )
}

function StatCard({ icon, label, value, detail, tone }) {
  return <article className="stat-card"><div className={`stat-icon ${tone}`}>{icon}</div><div className="stat-copy"><span>{label}</span><strong>{value}</strong><small>{detail}</small></div><ArrowUpRight className="stat-arrow" size={15} /></article>
}

function AnswerPanel({ result, activeTab, setActiveTab, retrievalRows }) {
  const [expandedCitation, setExpandedCitation] = useState(1)
  const citations = result.citations || []
  const grounding = result.grounding || {}
  const retrievalNames = Object.keys(result.retrieval || {})
  const score = Number(grounding.grounding_score || 0)

  return <section className="results-area">
    <div className="result-title-row"><div><div className="eyebrow result-eyebrow"><CheckCircle2 size={14} /> ANSWER READY</div><h2>Here’s what I found</h2></div><span className="latency-pill"><Clock3 size={14} /> {Math.round(result.latency?.total_ms || 0)} ms</span></div>
    <article className="answer-card">
      <div className="answer-topline"><span className={`answer-status ${result.answerable ? 'supported' : 'abstained'}`}><span />{result.answerable ? 'Evidence found' : 'Not enough evidence'}</span><span className="confidence-label">Confidence <strong>{(Number(result.confidence || 0) * 100).toFixed(0)}%</strong></span></div>
      <p className="answer-text">{result.answer}</p>
      <div className="answer-meta"><span><BookOpen size={15} /> {citations.length} {citations.length === 1 ? 'source' : 'sources'}</span><span><Check size={15} /> {score ? `${(score * 100).toFixed(0)}% grounded` : 'Citation check complete'}</span>{result.query_id && <span className="query-id">Query #{result.query_id}</span>}</div>
    </article>

    <div className="result-columns">
      <section className="panel citations-panel"><div className="panel-heading"><div><span className="panel-icon citation-icon"><BookOpen size={16} /></span><div><h3>Sources & citations</h3><p>Evidence used to form the answer</p></div></div><span className="count-badge">{citations.length}</span></div>
        {citations.length ? <div className="citation-list">{citations.map((citation) => <article key={`${citation.chunk_id}-${citation.index}`} className={`citation-item ${expandedCitation === citation.index ? 'expanded' : ''}`}><button className="citation-head" onClick={() => setExpandedCitation(expandedCitation === citation.index ? 0 : citation.index)}><span className="citation-number">{String(citation.index).padStart(2, '0')}</span><span className="citation-title"><strong>{citation.document_id || citation.chunk_id}</strong><small>{citation.source || 'Source document'}</small></span><ChevronDown size={15} /></button>{expandedCitation === citation.index && <p className="citation-text">{citation.text}</p>}</article>)}</div> : <div className="empty-panel">No citations were returned for this answer.</div>}
      </section>

      <section className="panel audit-panel"><div className="panel-heading"><div><span className="panel-icon audit-icon"><ShieldCheck size={16} /></span><div><h3>Grounding audit</h3><p>Claim-level evidence verification</p></div></div><span className={`audit-score ${score >= 0.7 ? 'good' : ''}`}>{Math.round(score * 100)}%</span></div>
        <div className="audit-metrics"><div><span>Grounding score</span><strong>{(Number(grounding.grounding_score || 0) * 100).toFixed(0)}<small>%</small></strong><div className="meter"><i style={{ width: `${Math.min(score * 100, 100)}%` }} /></div></div><div><span>Citation coverage</span><strong>{(Number(grounding.citation_coverage || 0) * 100).toFixed(0)}<small>%</small></strong><div className="meter violet"><i style={{ width: `${Math.min(Number(grounding.citation_coverage || 0) * 100, 100)}%` }} /></div></div></div>
        <div className="claim-list"><div className="claim-list-title">CLAIMS CHECKED <span>{(result.claims || []).length}</span></div>{result.claims?.length ? result.claims.map((claim, index) => { const status = claim.status || (claim.supported ? 'SUPPORTED' : 'UNSUPPORTED'); const supported = status === 'SUPPORTED'; const partial = status === 'PARTIALLY_SUPPORTED'; return <div className="claim-row" key={`${claim.claim || claim.text || 'claim'}-${index}`}><span className={`claim-check ${supported ? 'is-supported' : partial ? 'is-partial' : 'is-unsupported'}`}>{supported ? <Check size={12} /> : partial ? <CircleHelp size={12} /> : <X size={12} />}</span><span>{claim.claim || claim.text || claim.statement || JSON.stringify(claim)}</span></div> }) : <p className="no-claims">No individual claims were extracted.</p>}</div>
        <div className="audit-foot"><span><ShieldCheck size={14} /> Unsupported claims <strong>{grounding.unsupported_claims ?? 0}</strong></span><span><Clock3 size={14} /> {Math.round(result.latency?.verification_ms || 0)} ms verification</span></div>
      </section>
    </div>

    <section className="panel retrieval-panel"><div className="panel-heading retrieval-heading"><div><span className="panel-icon retrieval-icon"><Layers3 size={16} /></span><div><h3>Retrieval trace</h3><p>See how passages ranked through the pipeline</p></div></div><span className="trace-method">{(result.retrieval_method || '').replaceAll('_', ' ')}</span></div>
      <div className="retrieval-tabs">{retrievalNames.map((name) => <button key={name} className={activeTab === name ? 'active' : ''} onClick={() => setActiveTab(name)}>{name.replaceAll('_', ' ')} <span>{result.retrieval[name]?.length || 0}</span></button>)}</div>
      <div className="table-scroll"><table><thead><tr><th>RANK</th><th>DOCUMENT</th><th>PASSAGE</th><th>SCORE</th><th>SOURCE</th></tr></thead><tbody>{retrievalRows.length ? retrievalRows.map((row, index) => <tr key={`${row.chunk_id}-${index}`}><td><span className="rank-number">{row.rank || index + 1}</span></td><td className="table-document">{row.document_id}</td><td>{row.chunk_id}</td><td><span className="score-cell">{Number(row.score || 0).toFixed(3)}</span></td><td className="table-source">{row.source}</td></tr>) : <tr><td colSpan="5" className="no-rows">No passages in this retrieval stage.</td></tr>}</tbody></table></div>
      <div className="retrieval-foot"><span><Activity size={14} /> {retrievalRows.length} passages in this stage</span><button onClick={() => document.querySelector('.retrieval-panel')?.scrollIntoView({ behavior: 'smooth' })}>View full trace <ArrowDown size={14} /></button></div>
    </section>
  </section>
}

export default App