"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { normalizeName } = require("../src/normalize.js");

test("normalizeName trims, lower-cases, dashes whitespace and drops other characters", () => {
  assert.equal(normalizeName("  Ada   Lovelace! "), "ada-lovelace");
  assert.equal(normalizeName("Core\tPlatform (EU)"), "core-platform-eu");
  assert.equal(normalizeName(" ?! "), "");
});
