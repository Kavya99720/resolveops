import { useEffect, useReducer, useRef, useState } from "react";
import type { ApiClient } from "../api/client";
import type { OrderRow } from "../api/types";
import { chatReducer, initialChatState } from "./chatState";
import type { ChatAction } from "./chatState";
import { Composer } from "./Composer";
import type { Draft } from "./Composer";
import { greetingFor } from "./demoCustomers";
import type { ActiveSession } from "./demoCustomers";
import { ErrorNotice } from "./ErrorNotice";
import { ExampleButtons } from "./ExampleButtons";
import { MessageList } from "./MessageList";
import { OrderPicker } from "./OrderPicker";
import { sendTurn } from "./sendTurn";
import { TrailPanel } from "./TrailPanel";
import { latestTrace } from "./trail";

export interface ChatScreenProps {
  client: Pick<ApiClient, "sendMessage" | "listOrders">;
  session: ActiveSession;
  onChangeCustomer: () => void;
}

/** The chat for one demo session: messages, examples, notices and the input row. */
export function ChatScreen({ client, session, onChangeCustomer }: ChatScreenProps) {
  const [state, dispatch] = useReducer(chatReducer, greetingFor(session.customer), initialChatState);
  const inFlight = useRef(false);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const sending = state.phase === "sending";
  const trail = latestTrace(state.messages);
  const [orders, setOrders] = useState<OrderRow[]>([]);
  const [draft, setDraft] = useState<Draft | null>(null);

  useEffect(() => {
    // The order list is a convenience: if it cannot load, the chat works without it.
    let cancelled = false;
    client
      .listOrders(session.sessionId)
      .then((rows) => {
        if (!cancelled) setOrders(rows);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [client, session.sessionId]);

  useEffect(() => {
    if (state.phase === "idle") inputRef.current?.focus(); // back to the input after each reply
  }, [state.phase, state.messages.length]);

  function run(text: string) {
    inFlight.current = true;
    void sendTurn(client, session.sessionId, text, (action: ChatAction) => {
      if (action.type === "reply" || action.type === "fail") inFlight.current = false;
      dispatch(action);
    });
  }

  function onSend(text: string) {
    if (inFlight.current) return;
    dispatch({ type: "send", text });
    run(text.trim());
  }

  function onRetry() {
    if (inFlight.current || state.pendingText === null) return;
    dispatch({ type: "retry" });
    run(state.pendingText);
  }

  return (
    <div className={trail.kind === "off" ? "chat-layout chat-layout-full" : "chat-layout"}>
      <div className="chat-col">
        <div className="chat-toolbar">
          <span className="chat-session">Demo session · customer {session.customer.firstName}</span>
          <button type="button" className="btn-secondary btn-small" onClick={onChangeCustomer}>
            Change customer
          </button>
        </div>
        <MessageList messages={state.messages} sending={sending} />
        {state.error ? (
          <ErrorNotice
            error={state.error}
            onRetry={onRetry}
            onDismiss={() => dispatch({ type: "dismiss" })}
          />
        ) : null}
        {session.customer.examples.length > 0 ? (
          <ExampleButtons examples={session.customer.examples} disabled={sending} onPick={onSend} />
        ) : null}
        <OrderPicker
          orders={orders}
          disabled={sending}
          onPick={(text) => setDraft((old) => ({ id: (old?.id ?? 0) + 1, text }))}
        />
        <Composer disabled={sending} onSend={onSend} inputRef={inputRef} draft={draft} />
      </div>
      <TrailPanel status={trail} phase={state.phase} customerName={session.customer.firstName} />
    </div>
  );
}
