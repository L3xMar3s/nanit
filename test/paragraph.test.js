import test from "node:test";
import assert from "node:assert/strict";
import { repeatedParagraph } from "../src/nano-paragraph-guard.js";

test("distinguish repeated paragraphs from short and distinct blocks", () => {
  const block = "word ".repeat(18).trim();
  assert.ok(repeatedParagraph(block+"\n\nother\n\n"+block));
  assert.ok(repeatedParagraph(block+"\r\n \r\n"+block.replaceAll(" ", "   ")));
  assert.equal(repeatedParagraph(block+"\n\n"+block+"!"), false);
  assert.equal(repeatedParagraph(block+"\n"+block), false);
  assert.equal(repeatedParagraph("short\n\nshort"), false);
});
