---
doc_id: delivered-not-received
title: Delivered but not received
version: "2026-11"
---

*Fictional demo policy for DemoMart. Not a real store policy.*

## When a customer can make this claim
A "delivered but not received" claim is possible only when the tracking shows a DELIVERED event for the shipment. The customer must make the claim within 7 days of that DELIVERED event. After 7 days, DemoMart cannot accept the claim.

## If tracking does not show delivered
If the parcel is still in transit or out for delivery, this is not a delivered-but-not-received case. The agent shares the current tracking status and the expected date. If the parcel looks stuck, the agent can open a courier ticket so the courier investigates.

## Straightforward claims
A claim is straightforward when all of these are true: it is made within 7 days of delivery, the delivery was not confirmed with an OTP, and the customer has no earlier delivered-but-not-received claims in the last 90 days. In that case DemoMart can offer a refund or a reshipment of the missing order value. The agent can arrange it straight away if it is within the automatic limits (Rs 2,000 per action and Rs 5,000 per customer in 30 days). Anything above those limits needs a human to approve it.

## Delivery confirmed with an OTP
If the delivery was confirmed with the customer's OTP, a human reviews the case. The agent does not decide it. The agent tells the customer that the case has been passed to the team for review and does not promise a refund or a reshipment.

## Earlier claims
If the customer has made 1 or more delivered-but-not-received claims in the last 90 days, a human reviews the new claim. The agent explains that the case has been sent for review and does not promise a result.

## Claims made after 7 days
If the DELIVERED event is more than 7 days old, the claim is declined. The agent explains the 7-day rule politely. The agent does not make exceptions, even if the customer pushes or says that someone at DemoMart has agreed to one.

## Courier ticket
For any delivered-but-not-received case, the agent can also open a courier ticket so the courier checks the delivery. A courier ticket is not a refund, and the agent does not say it is.
