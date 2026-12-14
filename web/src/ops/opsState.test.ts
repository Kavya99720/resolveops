import { describe, expect, it } from "vitest";
import { ApiError } from "../api/errors";
import { decisionResult, detail, summary } from "./fixtures";
import { MAX_NOTE_LENGTH, canDecide, initialOpsState, opsReducer } from "./opsState";
import type { OpsAction, OpsState } from "./opsState";

function run(actions: OpsAction[], from: OpsState = initialOpsState()): OpsState {
  return actions.reduce(opsReducer, from);
}

/** A case is open and waiting for a decision. */
function openCase(overrides: Parameters<typeof detail>[0] = {}): OpsState {
  return run([
    { type: "select", id: 12, seq: 1 },
    { type: "detailLoaded", seq: 1, detail: detail(overrides) },
  ]);
}

describe("queue state", () => {
  it("starts on Waiting and loading", () => {
    const state = initialOpsState();
    expect(state.filter).toBe("pending");
    expect(state.list).toEqual({ phase: "loading" });
    expect(state.detail).toEqual({ phase: "none" });
    expect(state.decision).toEqual({ phase: "idle" });
  });

  it("keeps the old rows while a refresh runs", () => {
    const items = [summary()];
    const state = run([
      { type: "listLoading", seq: 1 },
      { type: "listLoaded", seq: 1, items },
      { type: "listLoading", seq: 2 },
    ]);
    expect(state.list).toEqual({ phase: "ready", items, refreshing: true });
  });

  it("drops an answer for an older request", () => {
    const state = run([
      { type: "listLoading", seq: 1 },
      { type: "listLoading", seq: 2 },
      { type: "listLoaded", seq: 1, items: [summary({ approval_id: 99 })] },
    ]);
    expect(state.list).toEqual({ phase: "loading" });
    const later = opsReducer(state, { type: "listLoaded", seq: 2, items: [] });
    expect(later.list).toEqual({ phase: "ready", items: [], refreshing: false });
  });

  it("records a failure of the current request only", () => {
    const error = new ApiError("network");
    const state = run([
      { type: "listLoading", seq: 2 },
      { type: "listFailed", seq: 1, error: new ApiError("server") },
      { type: "listFailed", seq: 2, error },
    ]);
    expect(state.list).toEqual({ phase: "error", error });
  });

  it("changing the filter clears the open case, the note and any decision", () => {
    const withNote = run([{ type: "note", text: "checked" }, { type: "askApprove" }], openCase());
    const state = opsReducer(withNote, { type: "filter", filter: "all", seq: 5 });
    expect(state.filter).toBe("all");
    expect(state.list).toEqual({ phase: "loading" });
    expect(state.selectedId).toBeNull();
    expect(state.detail).toEqual({ phase: "none" });
    expect(state.note).toBe("");
    expect(state.decision).toEqual({ phase: "idle" });
  });
});

describe("case state", () => {
  it("drops a late answer for a case the operator already moved away from", () => {
    const state = run([
      { type: "select", id: 1, seq: 1 },
      { type: "select", id: 2, seq: 2 },
      { type: "detailLoaded", seq: 1, detail: detail({ approval_id: 1 }) },
    ]);
    expect(state.selectedId).toBe(2);
    expect(state.detail).toEqual({ phase: "loading" });
    const done = opsReducer(state, { type: "detailLoaded", seq: 2, detail: detail({ approval_id: 2 }) });
    expect(done.detail.phase).toBe("ready");
  });

  it("selecting a case clears the note and the earlier decision", () => {
    const first = run([{ type: "note", text: "x" }, { type: "askApprove" }], openCase());
    const state = opsReducer(first, { type: "select", id: 13, seq: 2 });
    expect(state.note).toBe("");
    expect(state.decision).toEqual({ phase: "idle" });
    expect(state.detail).toEqual({ phase: "loading" });
  });

  it("a refresh keeps the case on screen and the finished decision", () => {
    let state = run([{ type: "askApprove" }, { type: "decide", kind: "approve" }], openCase());
    state = run([{ type: "decided", result: decisionResult() }, { type: "detailRefresh", seq: 2 }], state);
    expect(state.detail.phase).toBe("ready");
    expect(state.decision.phase).toBe("done");
    state = opsReducer(state, { type: "detailLoaded", seq: 2, detail: detail({ status: "APPROVED" }) });
    expect(state.detail.phase === "ready" && state.detail.detail.status).toBe("APPROVED");
    expect(state.decision.phase).toBe("done");
  });

  it("keeps a failure of the current case load", () => {
    const error = new ApiError("not_found", 404);
    const state = run([
      { type: "select", id: 1, seq: 1 },
      { type: "detailFailed", seq: 1, error },
    ]);
    expect(state.detail).toEqual({ phase: "error", error });
  });
});

describe("decision state", () => {
  it("Approve needs the confirmation step first", () => {
    const state = openCase();
    expect(canDecide(state, "approve")).toBe(false);
    expect(opsReducer(state, { type: "decide", kind: "approve" })).toBe(state);
    const confirming = opsReducer(state, { type: "askApprove" });
    expect(confirming.decision).toEqual({ phase: "confirming" });
    expect(canDecide(confirming, "approve")).toBe(true);
    expect(opsReducer(confirming, { type: "cancelConfirm" }).decision).toEqual({ phase: "idle" });
  });

  it("Deny needs no confirmation", () => {
    const state = openCase();
    expect(canDecide(state, "deny")).toBe(true);
    expect(opsReducer(state, { type: "decide", kind: "deny" }).decision).toEqual({ phase: "running", kind: "deny" });
  });

  it("a second click while a request runs changes nothing, so it can never send a second request", () => {
    const running = run([{ type: "askApprove" }, { type: "decide", kind: "approve" }], openCase());
    expect(running.decision).toEqual({ phase: "running", kind: "approve" });
    expect(canDecide(running, "approve")).toBe(false);
    expect(canDecide(running, "deny")).toBe(false);
    expect(opsReducer(running, { type: "decide", kind: "approve" })).toBe(running);
    expect(opsReducer(running, { type: "decide", kind: "deny" })).toBe(running);
    expect(opsReducer(running, { type: "askApprove" })).toBe(running);
  });

  it("does not let the note change while a request runs", () => {
    const typed = opsReducer(openCase(), { type: "note", text: "checked the bank" });
    const running = opsReducer(typed, { type: "decide", kind: "deny" });
    expect(opsReducer(running, { type: "note", text: "something else" })).toBe(running);
  });

  it("limits the note to 500 characters", () => {
    const state = opsReducer(openCase(), { type: "note", text: "x".repeat(MAX_NOTE_LENGTH + 50) });
    expect(state.note).toHaveLength(MAX_NOTE_LENGTH);
  });

  it("cannot start a decision on a case that is already decided", () => {
    const state = openCase({ status: "APPROVED" });
    expect(canDecide(state, "deny")).toBe(false);
    expect(opsReducer(state, { type: "askApprove" })).toBe(state);
    expect(opsReducer(state, { type: "decide", kind: "deny" })).toBe(state);
  });

  it("cannot decide before a case has loaded", () => {
    const loading = opsReducer(initialOpsState(), { type: "select", id: 1, seq: 1 });
    expect(canDecide(loading, "deny")).toBe(false);
  });

  it("finishes with the result, and a result or failure without a running request is ignored", () => {
    const state = openCase();
    expect(opsReducer(state, { type: "decided", result: decisionResult() })).toBe(state);
    expect(opsReducer(state, { type: "decideFailed", error: new ApiError("network") })).toBe(state);
    const running = opsReducer(state, { type: "decide", kind: "deny" });
    const done = opsReducer(running, { type: "decided", result: decisionResult() });
    expect(done.decision.phase).toBe("done");
  });

  it("after a failure the operator can try again, and the note is kept", () => {
    const error = new ApiError("network");
    let state = run([{ type: "note", text: "keep me" }, { type: "decide", kind: "deny" }], openCase());
    state = opsReducer(state, { type: "decideFailed", error });
    expect(state.decision).toEqual({ phase: "error", kind: "deny", error });
    expect(state.note).toBe("keep me");
    expect(canDecide(state, "deny")).toBe(true);
    expect(opsReducer(state, { type: "askApprove" }).decision).toEqual({ phase: "confirming" });
  });

  it("a finished decision locks the buttons until the case is selected again", () => {
    const state = run(
      [{ type: "decide", kind: "deny" }, { type: "decided", result: decisionResult() }],
      openCase(),
    );
    expect(canDecide(state, "deny")).toBe(false);
    expect(canDecide(state, "approve")).toBe(false);
  });
});
