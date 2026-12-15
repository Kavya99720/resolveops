import type { OrderRow } from "../api/types";
import { fillTextFor, orderLabel } from "./orders";

export interface OrderPickerProps {
  orders: OrderRow[];
  disabled: boolean;
  /** Called with the text to put in the message box. Nothing is sent. */
  onPick: (text: string) => void;
}

/** The customer's recent orders. Clicking one fills the message box; it never sends. */
export function OrderPicker({ orders, disabled, onPick }: OrderPickerProps) {
  if (orders.length === 0) return null;
  return (
    <div className="examples">
      <div className="examples-title" id="orders-title">
        YOUR RECENT ORDERS
      </div>
      <div className="examples-row" role="group" aria-labelledby="orders-title">
        {orders.map((order) => (
          <button
            key={order.order_id}
            type="button"
            className="example"
            disabled={disabled}
            onClick={() => onPick(fillTextFor(order))}
          >
            {orderLabel(order)}
          </button>
        ))}
      </div>
    </div>
  );
}
