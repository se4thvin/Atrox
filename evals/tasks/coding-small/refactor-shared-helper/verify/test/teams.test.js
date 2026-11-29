"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { teamSlug, groupByTeam } = require("../src/teams.js");

test("teamSlug prefixes the normalised name", () => {
  assert.equal(teamSlug(" Core  Platform (EU) "), "team-core-platform-eu");
});

test("groupByTeam groups members by normalised team", () => {
  const groups = groupByTeam([
    { name: "Ada", team: "Core Platform" },
    { name: "Grace", team: "core  platform" },
    { name: "Linus", team: "Tools!" },
  ]);
  assert.deepEqual(groups, { "core-platform": ["Ada", "Grace"], tools: ["Linus"] });
});
