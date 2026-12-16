import type { FormEvent, RefObject } from "react";
import { MAX_MESSAGE_LENGTH } from "./demoCustomers";

export interface ComposerProps {
  /** True while a turn runs: the input and the button are disabled. */
  disabled: boolean;
  /** The text in the box. The parent owns it, so it can fill the box (for example from an order). */
  value: string;
  onChange: (value: string) => void;
  /** Called with the trimmed text. The parent clears the box. */
  onSend: (text: string) => void;
  inputRef?: RefObject<HTMLInputElement | null>;
}

/** The input row: a labelled text input and a Send button. */
export function Composer({ disabled, value, onChange, onSend, inputRef }: ComposerProps) {
  const canSend = !disabled && value.trim() !== "";

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!canSend) return;
    onSend(value.trim());
  }

  return (
    <form className="composer" onSubmit={submit} aria-busy={disabled}>
      <label htmlFor="chat-input" className="visually-hidden">
        Message to support
      </label>
      <input
        id="chat-input"
        ref={inputRef}
        type="text"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        maxLength={MAX_MESSAGE_LENGTH}
        placeholder="Type your message"
        autoComplete="off"
        disabled={disabled}
      />
      <button type="submit" className="btn-primary" disabled={!canSend}>
        Send
      </button>
    </form>
  );
}
