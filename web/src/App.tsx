import { useRef, useState } from "react";
import type { KeyboardEvent } from "react";

type TabId = "customer" | "ops";

const TABS: { id: TabId; label: string }[] = [
  { id: "customer", label: "Customer" },
  { id: "ops", label: "Ops" },
];

const PLACEHOLDERS: Record<TabId, { mark: string; title: string; text: string }> = {
  customer: {
    mark: "C",
    title: "Customer chat",
    text: "Pick a demo customer and ask about an order. This screen arrives in the next step.",
  },
  ops: {
    mark: "O",
    title: "Ops approvals",
    text: "Review and decide requests that need a person. This screen arrives in a later step.",
  },
};

/** The app shell: header, accessible tabs (plain state, no router), content area, footer. */
export default function App() {
  const [tab, setTab] = useState<TabId>("customer");
  const tabRefs = useRef<Record<TabId, HTMLButtonElement | null>>({ customer: null, ops: null });

  /** Arrow keys, Home and End move between tabs (the WAI-ARIA tabs pattern). */
  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    const index = TABS.findIndex((t) => t.id === tab);
    let next = index;
    if (event.key === "ArrowRight") next = (index + 1) % TABS.length;
    else if (event.key === "ArrowLeft") next = (index - 1 + TABS.length) % TABS.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = TABS.length - 1;
    else return;
    event.preventDefault();
    const nextId = TABS[next].id;
    setTab(nextId);
    tabRefs.current[nextId]?.focus();
  }

  const placeholder = PLACEHOLDERS[tab];

  return (
    <div className="app">
      <header className="app-header">
        <div className="app-header-inner">
          <div className="brand">
            <span className="brand-mark" aria-hidden="true">
              R
            </span>
            <div className="brand-text">
              <span className="brand-name">ReturnPilot</span>
              <span className="brand-sub">DemoMart support</span>
            </div>
          </div>
          <div className="tabs" role="tablist" aria-label="Screens" onKeyDown={onKeyDown}>
            {TABS.map((t) => (
              <button
                key={t.id}
                ref={(el) => {
                  tabRefs.current[t.id] = el;
                }}
                type="button"
                role="tab"
                id={`tab-${t.id}`}
                aria-selected={tab === t.id}
                aria-controls={`panel-${t.id}`}
                tabIndex={tab === t.id ? 0 : -1}
                className="tab"
                onClick={() => setTab(t.id)}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>
      </header>

      <main className="app-main">
        <section
          role="tabpanel"
          id={`panel-${tab}`}
          aria-labelledby={`tab-${tab}`}
          tabIndex={0}
          className="card"
        >
          <div className="empty-state">
            <span className="empty-state-mark" aria-hidden="true">
              {placeholder.mark}
            </span>
            <h1>{placeholder.title}</h1>
            <p>{placeholder.text}</p>
          </div>
        </section>
      </main>

      <footer className="app-footer">Demo project. Fictional store. Not real support.</footer>
    </div>
  );
}
