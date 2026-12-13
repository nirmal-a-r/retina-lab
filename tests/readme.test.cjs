const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");

test("README paths and section links resolve with exact casing", () => {
  const markdown = fs.readFileSync("README.md", "utf8");
  const headings = new Set(
    [...markdown.matchAll(/^##+ (.+)$/gm)].map(([, heading]) =>
      "#" + heading.trim().toLowerCase().replace(/[^\w -]/g, "").replace(/ /g, "-")
    )
  );
  for (const [, target] of markdown.matchAll(/\]\(([^)]+)\)/g)) {
    if (/^https?:/.test(target)) continue;
    if (target.startsWith("#")) {
      assert.ok(headings.has(target), "Missing heading " + target);
      continue;
    }
    let parent = ".";
    for (const part of target.split("/")) {
      assert.ok(fs.readdirSync(parent).includes(part), "Missing path " + target);
      parent += "/" + part;
    }
  }
});
