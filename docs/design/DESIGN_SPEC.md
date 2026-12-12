# ResolveOps UI design spec: "Blueprint" (chosen option C)

Status: chosen design for M6. Reference renders: `blueprint_chat.html` and `blueprint_operator.html` in this folder (open in a browser; plain HTML and CSS, fictional data). Copy these values; do not invent a different look.

## Idea
An engineering drawing. The customer chat is on the left, and a "decision trail" panel on the right shows what the system did, step by step: records read, model proposal, Gateway verdict, human step, audit. The yellow verdict badge (EXECUTE / NEEDS_APPROVAL / DENY) is the single loudest element on the screen.

## Tokens
- Page background: `#0b3a6e` with a grid: two `linear-gradient(rgba(150,200,255,.12) 1px, transparent 1px)` layers (horizontal and 90deg), `background-size: 28px 28px`.
- Text: `#eaf4ff`. Muted text: `#a9c8ee`. Line colour: `#7fb4f0` (dividers `rgba(127,180,240,.55)`).
- Panel: background `rgba(5,30,60,.6)`, border `1px solid #7fb4f0`, border-radius 0, padding 18px 20px.
- Header bar: height 64px, background `rgba(5,30,60,.8)`, bottom border `1px solid #7fb4f0`.
- Customer bubble: background `#eaf4ff`, text `#0b2a4e`. Agent bubble: background `rgba(5,30,60,.8)`, border `1px solid #7fb4f0`, text `#eaf4ff`. Radius 0 everywhere.
- Accent (yellow): `#ffd34d`, text on yellow `#0b2a4e`. OK/safe text: `#7ef0c1`.
- Verdict badge: yellow background, navy text, bold, letter-spacing .06em, no radius.
- Chips (tool names, proof chips): `1px solid #7fb4f0`, background `rgba(127,180,240,.12)`, mono 12 to 13px, padding 5px 10px.
- Buttons: primary = yellow background, navy text, bold, no radius, height 48px. Secondary = transparent, `1px solid #7fb4f0`.
- Inputs: background `rgba(5,30,60,.8)`, `1px solid #7fb4f0`, height 44 to 48px.
- Fonts: Space Grotesk (UI text, weights 400/500/700) and Space Mono (ids, amounts, codes, chips), both from Google Fonts. Body 16px in chat, 13 to 15px in panels.
- Timeline rail: 2px left border `#7fb4f0`, nodes are 14px circles; the active node (the Gateway step) is filled yellow.

## Customer screen (1280 wide reference)
- Left: chat column (messages, then a "PROOF FROM YOUR RECORDS, WRITTEN BY CODE" row of chips, then the input row). Right: 450px "Behind the scenes: decision trail" panel.
- Proof chips and trail text come from the API (`evidence` and `trace` fields). The model writes none of it.
- Friendly labels: the UI never shows raw function names. Map tools to plain words: get_order = Order, get_payments = Payments, get_refunds = Refunds, get_shipment_timeline = Shipment, search_policy = Policy, propose_action = Proposal. The raw name may appear only as a tooltip or in the ops/debug view.
- Trail steps in order: Message received, Records looked up (tool chips), Model proposed, Gateway decided (verdict badge, reason code, rule line), Waiting for a human (or Executed / Denied), Audit written.
- A three-step strip above the trail: 1 Model proposes, 2 Code decides, 3 Humans approve. The current step is yellow.

## Operator screen
- Three panels: case summary, evidence plus audit trail, decision. The decision panel has the verdict badge, a note field for the audit log, and Approve / Deny buttons. It states that approving runs the Gateway again with the same idempotency key and that the screen cannot move money by itself.
- The operator key lives in memory only (never localStorage, never a Vite variable).

## Rules
- Plain CSS, no UI library, no new dependency. Render replies as plain text (no dangerouslySetInnerHTML).
- Contrast: keep text at 4.5:1 or better. Never use colour alone for the verdict; always print the word.
- The trace panel is on by default and can be turned off with a flag for a public demo.
