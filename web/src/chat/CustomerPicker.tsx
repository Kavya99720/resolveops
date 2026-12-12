import { useState } from "react";
import type { ApiClient } from "../api/client";
import { ApiError } from "../api/errors";
import { ErrorNotice } from "./ErrorNotice";
import { DEMO_CUSTOMERS } from "./demoCustomers";
import type { ActiveSession, DemoCustomer } from "./demoCustomers";

export interface CustomerPickerProps {
  client: Pick<ApiClient, "createSession">;
  onPicked: (session: ActiveSession) => void;
}

/** The demo login: the visitor clicks a customer's name. The id comes from our fixed list. */
export function CustomerPicker({ client, onPicked }: CustomerPickerProps) {
  const [pending, setPending] = useState<DemoCustomer | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [last, setLast] = useState<DemoCustomer | null>(null);

  async function pick(customer: DemoCustomer) {
    setPending(customer);
    setLast(customer);
    setError(null);
    try {
      const session = await client.createSession(customer.id);
      onPicked({ sessionId: session.session_id, customer });
    } catch (caught) {
      setError(caught instanceof ApiError ? caught : new ApiError("server"));
      setPending(null);
    }
  }

  return (
    <section className="picker" aria-labelledby="picker-title">
      <h1 id="picker-title">Pick a demo customer</h1>
      <p className="picker-text">
        This is a demo with fictional data. Choose who you are, then ask about an order.
      </p>
      <div className="picker-list">
        {DEMO_CUSTOMERS.map((customer) => (
          <button
            key={customer.id}
            type="button"
            className="customer-card"
            disabled={pending !== null}
            onClick={() => void pick(customer)}
          >
            <span className="customer-name">{customer.name}</span>
            <span className="customer-hint">{customer.hint}</span>
          </button>
        ))}
      </div>
      {pending ? (
        <div className="working" role="status">
          <span>Opening a session for {pending.firstName}…</span>
        </div>
      ) : null}
      {error && last ? <ErrorNotice error={error} onRetry={() => void pick(last)} /> : null}
      <p className="picker-note">Demo project. Fictional store. Not real support.</p>
    </section>
  );
}
