---
doc_id: double-charge
title: Charged twice for one order
version: "2026-11"
---

*Fictional demo policy for DemoMart. Not a real store policy.*

## What counts as a double charge
A payment is CAPTURED when DemoMart has actually collected the money. An order is double charged when it has 2 or more CAPTURED payments. Only then is a duplicate refund possible. The agent checks the payments on the order before saying anything to the customer.

## How much is refundable
Only the duplicate amount is refundable. That is the money collected above the order total. The original payment for the order is never refunded as part of a double charge. If part of the duplicate has already been refunded, only what is left of the duplicate can be refunded.

## Auto-reversed or authorised payments
Sometimes the second payment shows as AUTO_REVERSED or only AUTHORIZED. That is not a duplicate charge, because the money was never collected. The bank releases the hold or reverses the payment on its own, usually within several business days. No refund is needed, and the agent does not create one. The agent explains this and asks the customer to wait for the bank.

## Only one payment on the order
If the order has just one CAPTURED payment, there is no double charge, and DemoMart cannot refund a duplicate. The same applies when the customer paid for two different orders. Each order paid once is correct, even if the amounts look alike. The agent explains which payments belong to which order.

## The duplicate was already refunded
If the duplicate amount has already been refunded, no second refund is created. The agent shares the status of the existing refund and the timeline for the customer's payment method. See the refund timelines policy.

## Large duplicate amounts
A duplicate refund within the automatic limit (Rs 2,000 per action and Rs 5,000 per customer in 30 days) can go ahead straight away. A duplicate above those limits needs a human to approve it. The agent tells the customer that the request has been sent for approval.

## What the agent tells the customer
The agent says what the system shows: how many payments were collected, which one is the duplicate, and what happens next. The agent does not promise the refund until the system confirms it.
