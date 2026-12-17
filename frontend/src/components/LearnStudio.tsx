import React, { useMemo, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  BookOpen,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  FlaskConical,
  Play,
  X,
} from "lucide-react";
import {
  CHAPTERS,
  LAB_PRESETS,
  LAB_PRESET_LIST,
  PAPERS,
  PAPER_LIST,
  VLA_MODEL_TABLE,
  type ChapterId,
  type LabPreset,
  type PaperCategory,
} from "../data/curriculum";
import {
  DualSystemRoboticsDiagram,
  RoboticsShiftDiagram,
  VlaActionDecoderDiagram,
  VlmBridgeDiagram,
} from "./ConceptDiagrams";

type Props = {
  activeChapter: ChapterId;
  onSelectChapter: (chapter: ChapterId) => void;
  onLaunchPreset: (preset: LabPreset) => void;
  onOpenLab: () => void;
};

const NAV_ORDER: { id: ChapterId; index: string; title: string; meta: string }[] = [
  ...CHAPTERS.map((ch) => ({
    id: ch.id,
    index: ch.index,
    title: ch.navTitle,
    meta: ch.readTime,
  })),
  {
    id: "papers",
    index: "06",
    title: "Papers & Citations",
    meta: `${PAPER_LIST.length} refs`,
  },
];

const CATEGORY_LABELS: Record<"all" | PaperCategory, string> = {
  all: "All Papers",
  vlm: "VLM Foundations",
  control: "Action & Control",
  vla: "VLA Systems",
  reasoning: "Reasoning & RL",
  data: "Datasets",
};

export default function LearnStudio({
  activeChapter,
  onSelectChapter,
  onLaunchPreset,
  onOpenLab,
}: Props) {
  const [deepDiveOpen, setDeepDiveOpen] = useState(false);
  const [deepDiveTabIdx, setDeepDiveTabIdx] = useState(0);
  const [selectedPaperId, setSelectedPaperId] = useState<string | null>(null);
  const [paperFilter, setPaperFilter] = useState<"all" | PaperCategory>("all");

  const chapterSpec = useMemo(
    () => CHAPTERS.find((c) => c.id === activeChapter) ?? null,
    [activeChapter]
  );

  const navIdx = NAV_ORDER.findIndex((n) => n.id === activeChapter);
  const prevNav = navIdx > 0 ? NAV_ORDER[navIdx - 1] : null;
  const nextNav = navIdx < NAV_ORDER.length - 1 ? NAV_ORDER[navIdx + 1] : null;

  const filteredPapers = useMemo(() => {
    if (paperFilter === "all") return PAPER_LIST;
    return PAPER_LIST.filter((p) => p.category === paperFilter);
  }, [paperFilter]);

  const activePaper = selectedPaperId ? PAPERS[selectedPaperId] ?? null : null;

  const activeDeepTab =
    chapterSpec && chapterSpec.deepDiveTabs.length > 0
      ? chapterSpec.deepDiveTabs[Math.min(deepDiveTabIdx, chapterSpec.deepDiveTabs.length - 1)]
      : null;

  function handleSwitchChapter(next: ChapterId) {
    onSelectChapter(next);
    setDeepDiveOpen(false);
    setDeepDiveTabIdx(0);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  return (
    <div className="learn-layout">
      {/* Left Sticky Field Guide Navigation */}
      <aside className="learn-rail" aria-label="Curriculum chapters">
        <div className="rail-title-block">
          <span className="eyebrow">FIELD GUIDE · 18 MIN TOTAL</span>
          <h2>VLM &amp; VLA in Robotics</h2>
        </div>

        <nav className="chapter-nav">
          {NAV_ORDER.map((item) => {
            const active = item.id === activeChapter;
            return (
              <button
                type="button"
                key={item.id}
                className={`chapter-nav-btn ${active ? "active" : ""}`}
                onClick={() => handleSwitchChapter(item.id)}
              >
                <span className="chap-num">{item.index}</span>
                <span className="chap-copy">
                  <strong>{item.title}</strong>
                  <small>{item.meta}</small>
                </span>
              </button>
            );
          })}
        </nav>

        <div className="rail-lab-card">
          <span className="eyebrow">INTERACTIVE MICROSCOPE</span>
          <p>
            See real PyTorch cross-attention, 3D inverse kinematics, and neuron ablation live.
          </p>
          <button type="button" className="rail-lab-btn" onClick={onOpenLab}>
            <FlaskConical size={13} /> Open Live 3D Lab
          </button>
        </div>
      </aside>

      {/* Main Calm Reading Canvas (One Chapter at a Time) */}
      <main className="learn-article">
        {activeChapter === "papers" ? (
          <section className="chapter-sheet">
            <header className="chapter-head">
              <span className="eyebrow">CHAPTER 06 · PRIMARY SOURCES</span>
              <h2>Cited Papers &amp; Reading Room</h2>
              <p className="chapter-lead">
                Every architectural claim, equation, and benchmark in this guide comes directly from the primary papers below. Click any title to open the paper on arXiv.
              </p>
            </header>

            <div className="papers-toolbar">
              <div className="seg-group" role="group" aria-label="Filter references by topic">
                {(Object.keys(CATEGORY_LABELS) as ("all" | PaperCategory)[]).map((cat) => (
                  <button
                    type="button"
                    key={cat}
                    className={paperFilter === cat ? "active" : ""}
                    onClick={() => setPaperFilter(cat)}
                  >
                    {CATEGORY_LABELS[cat]}
                  </button>
                ))}
              </div>
              <span className="mono papers-count">{filteredPapers.length} papers</span>
            </div>

            <div className="paper-list">
              {filteredPapers.map((p) => (
                <article
                  key={p.id}
                  className={`paper-row ${selectedPaperId === p.id ? "highlighted" : ""}`}
                >
                  <div className="paper-meta-col">
                    <span className="paper-year mono">{p.year}</span>
                    <span className={`paper-cat cat-${p.category}`}>{p.category.toUpperCase()}</span>
                  </div>
                  <div className="paper-main-col">
                    <div className="paper-title-line">
                      <a href={p.url} target="_blank" rel="noreferrer">
                        {p.title}
                        <ExternalLink size={12} />
                      </a>
                    </div>
                    <div className="paper-authors">
                      {p.authors}
                      {p.arxivId && <code className="paper-arxiv">arXiv:{p.arxivId}</code>}
                    </div>
                    <p className="paper-takeaway">{p.takeaway}</p>
                  </div>
                </article>
              ))}
            </div>
          </section>
        ) : (
          chapterSpec && (
            <section className="chapter-sheet">
              <header className="chapter-head">
                <span className="eyebrow">
                  CHAPTER {chapterSpec.index} · {chapterSpec.readTime.toUpperCase()}
                </span>
                <h2>{chapterSpec.headline}</h2>
                <p className="chapter-lead">{chapterSpec.lead}</p>
              </header>

              {/* Chapter-specific Interactive Visual Blueprint */}
              {chapterSpec.id === "vlm" && (
                <VlmBridgeDiagram onSelectPaper={setSelectedPaperId} />
              )}
              {chapterSpec.id === "vla" && (
                <VlaActionDecoderDiagram onSelectPaper={setSelectedPaperId} />
              )}
              {chapterSpec.id === "solving" && (
                <RoboticsShiftDiagram onSelectPaper={setSelectedPaperId} />
              )}
              {chapterSpec.id === "robotics" && (
                <DualSystemRoboticsDiagram onSelectPaper={setSelectedPaperId} />
              )}

              {/* 3 Calm Scannable Concept Blocks (Chapters 01–04) */}
              {chapterSpec.points.length > 0 && (
                <div className="concept-grid">
                  {chapterSpec.points.map((pt) => (
                    <article key={pt.label} className="concept-card">
                      <span className="concept-label">{pt.label}</span>
                      <h3>{pt.title}</h3>
                      <p>{pt.body}</p>
                      <div className="cite-chip-row">
                        {pt.paperIds.map((pid) => {
                          const ref = PAPERS[pid];
                          if (!ref) return null;
                          return (
                            <button
                              type="button"
                              key={pid}
                              className={`cite-chip ${selectedPaperId === pid ? "active" : ""}`}
                              onClick={() => setSelectedPaperId(pid)}
                              title={`${ref.title} (${ref.year})`}
                            >
                              {ref.citeLabel}
                            </button>
                          );
                        })}
                      </div>
                    </article>
                  ))}
                </div>
              )}

              {/* Chapter 05: 4 Guided Lab Experiments */}
              {chapterSpec.id === "lab" && (
                <div className="experiment-grid">
                  {LAB_PRESET_LIST.map((exp, idx) => (
                    <article key={exp.id} className="experiment-card">
                      <div className="exp-head">
                        <span className="concept-label">
                          LAB 0{idx + 1} · {exp.tag}
                        </span>
                        <code className="exp-prompt">&ldquo;{exp.prompt}&rdquo;</code>
                      </div>
                      <h3>{exp.title}</h3>
                      <p className="exp-concept">{exp.conceptSummary}</p>
                      <p className="exp-watch">
                        <strong>Watch for:</strong> {exp.watchFor}
                      </p>
                      <div className="exp-foot">
                        <div className="cite-chip-row">
                          {exp.paperIds.map((pid) => {
                            const ref = PAPERS[pid];
                            if (!ref) return null;
                            return (
                              <button
                                type="button"
                                key={pid}
                                className={`cite-chip ${selectedPaperId === pid ? "active" : ""}`}
                                onClick={() => setSelectedPaperId(pid)}
                              >
                                {ref.citeLabel}
                              </button>
                            );
                          })}
                        </div>
                        <button
                          type="button"
                          className="launch-exp-btn"
                          onClick={() => onLaunchPreset(exp)}
                        >
                          <Play size={12} fill="currentColor" /> Launch
                        </button>
                      </div>
                    </article>
                  ))}
                </div>
              )}

              {/* Progressive Disclosure: Collapsed Tabbed "Go Deeper" Drawer */}
              {activeDeepTab && (
                <div className="deep-dive-box">
                  <button
                    type="button"
                    className="deep-dive-toggle"
                    onClick={() => setDeepDiveOpen((o) => !o)}
                    aria-expanded={deepDiveOpen}
                  >
                    <span>
                      <BookOpen size={13} />
                      <strong>Go Deeper:</strong> {chapterSpec.deepDiveTitle}
                    </span>
                    <span className="deep-dive-meta">
                      {chapterSpec.deepDiveTabs.length > 1 && (
                        <small className="mono">{chapterSpec.deepDiveTabs.length} tabs</small>
                      )}
                      {deepDiveOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
                    </span>
                  </button>

                  {deepDiveOpen && (
                    <div className="deep-dive-body">
                      {chapterSpec.deepDiveTabs.length > 1 && (
                        <div className="deep-dive-tabs" role="tablist" aria-label="Deep dive topics">
                          {chapterSpec.deepDiveTabs.map((tab, idx) => (
                            <button
                              type="button"
                              role="tab"
                              key={tab.id}
                              aria-selected={deepDiveTabIdx === idx}
                              className={deepDiveTabIdx === idx ? "active" : ""}
                              onClick={() => setDeepDiveTabIdx(idx)}
                            >
                              {tab.label}
                            </button>
                          ))}
                        </div>
                      )}

                      <div className="deep-dive-stack">
                        {activeDeepTab.items.map((item) => (
                          <div key={item.heading} className="deep-dive-item">
                            <h4>{item.heading}</h4>
                            {item.formula && (
                              <div className="formula-block mono">{item.formula}</div>
                            )}
                            <p>{item.body}</p>
                            {item.paperIds && item.paperIds.length > 0 && (
                              <div className="cite-chip-row">
                                {item.paperIds.map((pid) => {
                                  const ref = PAPERS[pid];
                                  if (!ref) return null;
                                  return (
                                    <button
                                      type="button"
                                      key={pid}
                                      className={`cite-chip ${selectedPaperId === pid ? "active" : ""}`}
                                      onClick={() => setSelectedPaperId(pid)}
                                    >
                                      {ref.citeLabel}
                                    </button>
                                  );
                                })}
                              </div>
                            )}
                          </div>
                        ))}

                        {activeDeepTab.showModelTable && (
                          <div className="model-table-wrap">
                            <table className="model-table">
                              <thead>
                                <tr>
                                  <th>Model</th>
                                  <th>Backbone</th>
                                  <th>Action Head</th>
                                  <th>Control Rate / Scale</th>
                                  <th>Weights</th>
                                </tr>
                              </thead>
                              <tbody>
                                {VLA_MODEL_TABLE.map((row) => (
                                  <tr key={row.name}>
                                    <td>
                                      <button
                                        type="button"
                                        className="table-cite-link"
                                        onClick={() => setSelectedPaperId(row.paperId)}
                                      >
                                        {row.name}
                                      </button>
                                      <small className="mono"> {row.year}</small>
                                    </td>
                                    <td>{row.backbone}</td>
                                    <td>{row.actionHead}</td>
                                    <td className="mono">{row.speedOrScale}</td>
                                    <td>
                                      <span
                                        className={`weight-pill ${
                                          row.openWeights === "Open" ? "open" : "closed"
                                        }`}
                                      >
                                        {row.openWeights}
                                      </span>
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Bridge to Live Lab (Chapters 01–04) */}
              {chapterSpec.id !== "lab" && (
                <div className="lab-bridge-strip">
                  <div>
                    <span className="eyebrow">SEE IT IN ACTION</span>
                    <p>{chapterSpec.bridgeCta}</p>
                  </div>
                  <button
                    type="button"
                    className="play-ctrl"
                    onClick={() => {
                      const preset = LAB_PRESETS[chapterSpec.bridgePresetId];
                      if (preset) onLaunchPreset(preset);
                      else onOpenLab();
                    }}
                  >
                    <FlaskConical size={13} /> Open in Live Lab
                  </button>
                </div>
              )}
            </section>
          )
        )}

        {/* Clean Chapter Pagination Footer */}
        <footer className="chapter-pager">
          <div>
            {prevNav && (
              <button
                type="button"
                className="tool-btn"
                onClick={() => handleSwitchChapter(prevNav.id)}
              >
                <ArrowLeft size={13} /> {prevNav.index} · {prevNav.title}
              </button>
            )}
          </div>
          <div>
            {nextNav && (
              <button
                type="button"
                className="tool-btn pager-next"
                onClick={() => handleSwitchChapter(nextNav.id)}
              >
                {nextNav.index} · {nextNav.title} <ArrowRight size={13} />
              </button>
            )}
          </div>
        </footer>
      </main>

      {/* Non-Blocking Citation Peek Card (appears only when user clicks a citation pill) */}
      {activePaper && (
        <aside className="cite-peek" aria-label="Paper citation preview">
          <div className="cite-peek-head">
            <span className="eyebrow">
              CITED PAPER · {activePaper.year}
              {activePaper.arxivId ? ` · arXiv:${activePaper.arxivId}` : ""}
            </span>
            <button
              type="button"
              className="icon-btn"
              onClick={() => setSelectedPaperId(null)}
              title="Close citation preview"
            >
              <X size={13} />
            </button>
          </div>
          <h4>{activePaper.title}</h4>
          <p className="cite-peek-authors">{activePaper.authors}</p>
          <p className="cite-peek-body">{activePaper.takeaway}</p>
          <div className="cite-peek-actions">
            <a
              href={activePaper.url}
              target="_blank"
              rel="noreferrer"
              className="tool-btn active"
            >
              Read paper <ExternalLink size={12} />
            </a>
            {activeChapter !== "papers" && (
              <button
                type="button"
                className="tool-btn"
                onClick={() => handleSwitchChapter("papers")}
              >
                All {PAPER_LIST.length} citations
              </button>
            )}
          </div>
        </aside>
      )}
    </div>
  );
}
