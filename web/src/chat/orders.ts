import type { OrderRow } from "../api/types";
import { orderStatusLabel } from "../labels";

/**
 * The text put in the message box when the visitor picks an order. The visitor finishes the
 * sentence; nothing is sent until they press Send. The cursor goes at the end (after the space).
 */
export function fillTextFor(order: OrderRow): string {
  return order.item_name
    ? `My ${order.item_name} order ${order.order_id}: `
    : `My order ${order.order_id}: `;
}

/** The one-line label of an order button: id, what was ordered (if known), status, date, total. */
export function orderLabel(order: OrderRow): string {
  const parts = [
    order.order_id,
    ...(order.summary ? [order.summary] : []),
    orderStatusLabel(order.status),
    order.placed_on,
    order.total,
  ];
  return parts.join(" · ");
}
