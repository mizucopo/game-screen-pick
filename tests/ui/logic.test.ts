import { describe, expect, it } from "vitest";
import { formatFrameTime, redactCredentials } from "../../src/ui-logic";

describe("result time", () => {
  it("shows the actual frame to millisecond precision", () => {
    expect(formatFrameTime(1638.125)).toBe("00:27:18.125");
    expect(formatFrameTime(3599.9996)).toBe("01:00:00");
  });
});

describe("visible diagnostics", () => {
  it("redacts both credentials when one is a substring of the other", () => {
    expect(
      redactCredentials("Server reported test-key-extended twice: test-key.", [
        " test-key ",
        "test-key-extended",
      ]),
    ).toBe("Server reported [非表示] twice: [非表示].");
  });
});
