/** Detect an exact repeated paragraph without stopping on short list items. */
export function repeatedParagraph(text) {
  if (typeof text !== "string" || text.length < 162 || !text.includes("\n")) return false;
  const paragraphs = text.split(/\r?\n[\t ]*\r?\n/).map((part) => part.trim()).filter(Boolean);
  if (paragraphs.length < 2) return false;
  const last = paragraphs.at(-1).replace(/\s+/gu, " ");
  if (last.length < 80) return false;
  return paragraphs.slice(0, -1).some((part) => part.replace(/\s+/gu, " ") === last);
}
