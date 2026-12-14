import { describe, expect, it } from "vitest";
import { reasonSentence } from "../labels";
import { decisionMessage } from "./decisionMessage";
import { decisionResult } from "./fixtures";

describe("decisionMessage", () => {
  it("never shows the server's own message text", () => {
    const all = [
      decisionMessage("approve", decisionResult()),
      decisionMessage("deny", decisionResult({ approval_status: "REJECTED", action_status: "REJECTED" })),
      decisionMessage("approve", decisionResult({ blocked: true })),
    ];
    for (const message of all) {
      expect(JSON.stringify(message)).not.toContain("SERVER-TEXT-MUST-NOT-SHOW");
    }
  });

  it("says a refund was started, not completed, for REFUND_INITIATED", () => {
    expect(decisionMessage("approve", decisionResult()).text).toBe(
      "Approved and executed. The refund was started. It is not completed yet.",
    );
  });

  it("says processed only for REFUND_PROCESSED", () => {
    expect(decisionMessage("approve", decisionResult({ outcome_kind: "REFUND_PROCESSED" })).text).toBe(
      "Approved and executed. The refund was processed.",
    );
  });

  it("describes other executed actions with the same sentences as the trail panel", () => {
    expect(decisionMessage("approve", decisionResult({ outcome_kind: "RESHIPMENT_CREATED" })).text).toBe(
      "Approved and executed. A replacement shipment was set up.",
    );
    expect(decisionMessage("approve", decisionResult({ outcome_kind: "SOMETHING_NEW" })).text).toBe(
      "Approved and executed.",
    );
  });

  it("says nothing was changed when someone had already decided", () => {
    const message = decisionMessage("approve", decisionResult({ already_decided: true, approval_status: "REJECTED" }));
    expect(message.text).toBe("Someone had already decided this case, so nothing was changed. It is now rejected.");
  });

  it("says the request was blocked, with the reason sentences", () => {
    const message = decisionMessage(
      "approve",
      decisionResult({
        blocked: true,
        approval_status: "REJECTED",
        action_status: "REJECTED",
        reason_codes: ["REFUND_EXCEEDS_CAPTURED"],
      }),
    );
    expect(message.text).toBe("Blocked by the system rules. The request was not carried out.");
    expect(message.lines).toEqual([reasonSentence("REFUND_EXCEEDS_CAPTURED")]);
  });

  it("says the Gateway denied it again when the rerun says no", () => {
    const message = decisionMessage(
      "approve",
      decisionResult({ action_status: "DENIED", outcome_kind: "DENIED", reason_codes: ["NOT_A_DUPLICATE_CHARGE"] }),
    );
    expect(message.text).toBe("The Gateway denied it again. Nothing was done.");
    expect(message.lines).toEqual([reasonSentence("NOT_A_DUPLICATE_CHARGE")]);
  });

  it("says the action failed, and that money moved is not confirmed", () => {
    const message = decisionMessage("approve", decisionResult({ action_status: "FAILED", outcome_kind: "FAILED" }));
    expect(message.text).toBe("Approved, but the action failed. Money moved: not confirmed.");
  });

  it("says a denial did nothing and went to the audit log", () => {
    const message = decisionMessage(
      "deny",
      decisionResult({ approval_status: "REJECTED", action_status: "REJECTED", outcome_kind: "REJECTED" }),
    );
    expect(message.text).toBe("Denied. Nothing was done. Your note, if you wrote one, is in the audit log.");
  });

  it("does not claim a result for a case that is still in progress", () => {
    const message = decisionMessage(
      "approve",
      decisionResult({ action_status: "EXECUTING", outcome_kind: "IN_PROGRESS" }),
    );
    expect(message.text).toContain("not confirmed yet");
    expect(message.text).not.toContain("executed");
  });
});
