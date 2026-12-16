import { useRef } from "react";
import type { OrderRow } from "../api/types";
import { fillTextFor, orderLabel } from "./orders";

export interface OrderPickerProps {
  orders: OrderRow[];
  disabled: boolean;
  /** Called with the text to put in the message box. Nothing is sent. */
  onPick: (text: string) => void;
}

/**
 * The customer's recent orders, collapsed by default so the chat and the message box stay in view.
 * Clicking an order fills the message box (it never sends) and closes the list.
 */
export function OrderPicker({ orders, disabled, onPick }: OrderPickerProps) {
  const detailsRef = useRef<HTMLDetailsElement | null>(null);
  if (orders.length === 0) return null;
  return (
    <details className="orders" ref={detailsRef}>
      <summary className="orders-summary">Your recent orders ({orders.length})</summary>
      <div className="orders-list" role="group" aria-label="Your recent orders">
        {orders.map((order) => (
          <button
            key={order.order_id}
            type="button"
            className="example orders-item"
            disabled={disabled}
            onClick={() => {
              onPick(fillTextFor(order));
              if (detailsRef.current) detailsRef.current.open = false;
            }}
          >
            {orderLabel(order)}
          </button>
        ))}
      </div>
    </details>
  );
}
