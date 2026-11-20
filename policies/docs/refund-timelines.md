---
doc_id: refund-timelines
title: Refund timelines and statuses
version: "2026-11"
---

*Fictional demo policy for DemoMart. Not a real store policy.*

## How long a refund takes
At DemoMart, a refund always goes back to the payment method the customer used for the order. The time is counted in business days from the day the refund is initiated.

- UPI: 3 to 5 business days.
- Credit or debit card: 5 to 7 business days.
- Netbanking: 5 to 7 business days.
- Wallet: within 2 business days.

A refund is never paid to a different UPI ID, card, bank account or wallet, even if the customer asks.

## What the refund statuses mean
A DemoMart refund is always in one of three states.

- INITIATED: DemoMart has asked for the refund, but the money has not yet been sent to the bank.
- PROCESSED: DemoMart has sent the money to the bank. The customer should see it in their account soon.
- FAILED: the bank could not accept the money. Nothing has been paid yet.

## What an RRN is and when it appears
An RRN (Retrieval Reference Number) is a reference number that the bank or payment network gives for a completed transfer. The customer can show it to their bank to trace the money. At DemoMart, an RRN appears only after a refund is PROCESSED. An INITIATED or FAILED refund has no RRN. The agent only shares an RRN that is shown in the system and never makes one up.

## The refund has not arrived yet
If the refund is still inside the timeline for the payment method, explain the timeline and the current status. No second refund is created for the same order. If the refund is PROCESSED and has an RRN, ask the customer to check with their bank using the RRN, because banks can take a couple more days to show it. If the refund is still INITIATED after the full timeline has passed, the case is sent to a human team.

## Failed refunds
A FAILED refund can be retried only when no successful refund already exists for the order. The retry always goes to the original payment source. It never goes to a new UPI ID or account. If these conditions are not met, a human team looks at the case.

## What the agent can and cannot say
The agent can tell the customer the timeline and the status exactly as the system shows them. The agent does not promise an exact date or time for the money to arrive.
