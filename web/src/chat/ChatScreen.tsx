import { useEffect, useReducer, useRef, useState } from "react";
import type { ApiClient } from "../api/client";
import type { OrderRow } from "../api/types";
import { chatReducer, initialChatState } from "./chatState";
import type { ChatAction } from "./chatState";
import { Composer } from "./Composer";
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
  const [text, setText] = useState(""); // the message box: owned here so an order can fill it
  const [fillCount, setFillCount] = useState(0); // bumps on every order pick

  useEffect(() => {
    // The pick set the text and the count in one batch, so the input already shows the new text.
    const input = inputRef.current;
    if (fillCount === 0 || !input) return;
    input.focus();
    input.setSelectionRange(input.value.length, input.value.length);
  }, [fillCount]);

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

  function onComposerSend(message: string) {
    setText("");
    onSend(message);
  }

  function onPickOrder(fill: string) {
    setText(fill);
    setFillCount((count) => count + 1);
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
        <OrderPicker orders={orders} disabled={sending} onPick={onPickOrder} />
        <Composer
          disabled={sending}
          value={text}
          onChange={setText}
          onSend={onComposerSend}
          inputRef={inputRef}
        />
      </div>
      <TrailPanel status={trail} phase={state.phase} customerName={session.customer.firstName} />
    </div>
  );
}
