import { useEffect, useRef } from "react";
import type { ChatMessage } from "./chatState";
import { WorkingIndicator } from "./WorkingIndicator";

export function MessageBubble({ message }: { message: ChatMessage }) {
  const mine = message.role === "customer";
  return (
    <div className={`bubble ${mine ? "bubble-customer" : "bubble-agent"}`}>
      <span className="visually-hidden">{mine ? "You said: " : "Support said: "}</span>
      {/* Plain text only: React escapes it, and CSS keeps the line breaks. */}
      <p>{message.text}</p>
    </div>
  );
}

export interface MessageListProps {
  messages: ChatMessage[];
  sending: boolean;
}

/** The conversation. A polite live region, so a screen reader announces new replies. */
export function MessageList({ messages, sending }: MessageListProps) {
  const endRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    endRef.current?.scrollIntoView?.({ block: "end" });
  }, [messages.length, sending]);
  return (
    <div
      className="message-list"
      role="log"
      aria-live="polite"
      aria-relevant="additions"
      aria-label="Conversation"
      tabIndex={0}
    >
      {messages.map((message) => (
        <MessageBubble key={message.id} message={message} />
      ))}
      {sending ? <WorkingIndicator /> : null}
      <div ref={endRef} />
    </div>
  );
}
