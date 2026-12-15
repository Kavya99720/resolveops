import { useEffect, useRef, useState } from "react";
import type { FormEvent, RefObject } from "react";
import { MAX_MESSAGE_LENGTH } from "./demoCustomers";

/** Text to put in the box. A new object (a new `id`) fills it again, even with the same text. */
export interface Draft {
  id: number;
  text: string;
}

export interface ComposerProps {
  /** True while a turn runs: the input and the button are disabled. */
  disabled: boolean;
  onSend: (text: string) => void;
  inputRef?: RefObject<HTMLInputElement | null>;
  /** When it changes, the box is filled with its text and the cursor goes to the end. Never sent. */
  draft?: Draft | null;
}

/** The input row: a labelled text input and a Send button. */
export function Composer({ disabled, onSend, inputRef, draft }: ComposerProps) {
  const [value, setValue] = useState("");
  const ownRef = useRef<HTMLInputElement | null>(null);
  const ref = inputRef ?? ownRef;
  const moveCursor = useRef(false);
  const canSend = !disabled && value.trim() !== "";

  useEffect(() => {
    if (!draft) return;
    const text = draft.text.slice(0, MAX_MESSAGE_LENGTH);
    moveCursor.current = true;
    if (ref.current && ref.current.value === text) {
      setValue(text); // same text again: no re-render follows, so move the cursor now
      moveCursor.current = false;
      ref.current.focus();
      ref.current.setSelectionRange(text.length, text.length);
    } else {
      setValue(text);
    }
  }, [draft, ref]);

  useEffect(() => {
    // After the new value is in the input: focus it and put the cursor at the end.
    if (!moveCursor.current || !ref.current) return;
    moveCursor.current = false;
    const end = ref.current.value.length;
    ref.current.focus();
    ref.current.setSelectionRange(end, end);
  }, [value, ref]);

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!canSend) return;
    onSend(value.trim());
    setValue("");
  }

  return (
    <form className="composer" onSubmit={submit} aria-busy={disabled}>
      <label htmlFor="chat-input" className="visually-hidden">
        Message to support
      </label>
      <input
        id="chat-input"
        ref={ref}
        type="text"
        value={value}
        onChange={(event) => setValue(event.target.value)}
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
