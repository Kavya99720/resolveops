import { useState } from "react";

import { API_URL } from "./config";

type Tab = "customer" | "ops";

/** The app shell: a header with two tabs. The tab is plain state (no router). */
export default function App() {
  const [tab, setTab] = useState<Tab>("customer");

  return (
    <div className="app">
      <header className="app-header">
        <div className="brand">
          <span className="brand-mark">DM</span>
          <span className="brand-name">DemoMart Support</span>
        </div>
        <nav className="tabs" aria-label="Screens">
          <button
            type="button"
            className={tab === "customer" ? "tab active" : "tab"}
            aria-current={tab === "customer" ? "page" : undefined}
            onClick={() => setTab("customer")}
          >
            Customer
          </button>
          <button
            type="button"
            className={tab === "ops" ? "tab active" : "tab"}
            aria-current={tab === "ops" ? "page" : undefined}
            onClick={() => setTab("ops")}
          >
            Ops
          </button>
        </nav>
      </header>

      <main className="app-main">
        {tab === "customer" ? (
          <section className="panel">
            <h1>Customer chat</h1>
            <p className="muted">Coming in M6-4.</p>
          </section>
        ) : (
          <section className="panel">
            <h1>Ops approvals</h1>
            <p className="muted">Coming in M6-5.</p>
          </section>
        )}
      </main>

      <footer className="app-footer">Demo app, fictional data. API: {API_URL}</footer>
    </div>
  );
}
