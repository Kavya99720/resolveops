import type { ExampleMessage } from "./demoCustomers";

export interface ExampleButtonsProps {
  examples: ExampleMessage[];
  disabled: boolean;
  onPick: (text: string) => void;
}

/** Clickable example messages, so a visitor does not have to type. */
export function ExampleButtons({ examples, disabled, onPick }: ExampleButtonsProps) {
  return (
    <div className="examples">
      <div className="examples-title" id="examples-title">
        TRY AN EXAMPLE
      </div>
      <div className="examples-row" role="group" aria-labelledby="examples-title">
        {examples.map((example) => (
          <button
            key={example.id}
            type="button"
            className="example"
            disabled={disabled}
            title={example.text}
            onClick={() => onPick(example.text)}
          >
            {example.label}
          </button>
        ))}
      </div>
    </div>
  );
}
