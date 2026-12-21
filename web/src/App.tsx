import { useMemo, useRef, useState } from "react";
import type { KeyboardEvent } from "react";

import { createApiClient } from "./api/client";
import type { ApiClient } from "./api/client";
import { ChatScreen } from "./chat/ChatScreen";
import { CustomerPicker } from "./chat/CustomerPicker";
import type { ActiveSession } from "./chat/demoCustomers";
import type { OpsAuth } from "./api/types";
import { AUTH_LOST_NOTICE } from "./ops/opsErrors";
import { OpsScreen } from "./ops/OpsScreen";

type TabId = "customer" | "ops";

const TABS: { id: TabId; label: string }[] = [
  { id: "customer", label: "Customer" },
  { id: "ops", label: "Ops" },
];

export interface AppProps {
  /** Tests (and later steps) can pass their own client. */
  client?: ApiClient;
}

/** The app shell: header with tabs (plain state, no router) and the content area. */
export default function App({ client: injected }: AppProps) {
  const client = useMemo(() => injected ?? createApiClient(), [injected]);
  const [tab, setTab] = useState<TabId>("customer");
  const [session, setSession] = useState<ActiveSession | null>(null);
  // The operator's sign-in (token, username, role) lives here, in memory only, so changing tabs does not sign them out.
  const [opsAuth, setOpsAuth] = useState<OpsAuth | null>(null);
  const [opsNotice, setOpsNotice] = useState<string | null>(null);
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

  return (
    <div className="app">
      <header className="app-header">
        <div className="brand">
          <span className="brand-name">DemoMart Support</span>
          <span className="brand-sub">resolved by ResolveOps</span>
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
      </header>

      <main className="app-main">
        <section
          role="tabpanel"
          id={`panel-${tab}`}
          aria-labelledby={`tab-${tab}`}
          className="tab-panel"
        >
          {tab === "customer" ? (
            session ? (
              <ChatScreen
                key={session.sessionId}
                client={client}
                session={session}
                onChangeCustomer={() => setSession(null)}
              />
            ) : (
              <CustomerPicker client={client} onPicked={setSession} />
            )
          ) : (
            <OpsScreen
              client={client}
              auth={opsAuth}
              notice={opsNotice}
              onSignedIn={(auth) => {
                setOpsNotice(null);
                setOpsAuth(auth);
              }}
              onSignOut={() => {
                // Tell the server too, so the token stops working; a failure here changes nothing.
                if (opsAuth) void client.logout(opsAuth).catch(() => undefined);
                setOpsAuth(null);
                setOpsNotice(null);
              }}
              onAuthLost={() => {
                setOpsAuth(null);
                setOpsNotice(AUTH_LOST_NOTICE);
              }}
            />
          )}
        </section>
      </main>
    </div>
  );
}
