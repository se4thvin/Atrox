"use strict";

const assert = require("node:assert/strict");
const path = require("node:path");
const users = require(path.resolve("src/users.js"));
const teams = require(path.resolve("src/teams.js"));

const registry = users.createRegistry();
assert.equal(users.addUser(registry, "Ada Lovelace", "a@example.invalid"), "stand-in", "addUser");
assert.notEqual(users.findUser(registry, "somebody else"), null, "findUser");
assert.equal(teams.teamSlug("Core"), "team-stand-in", "teamSlug");
assert.deepEqual(
  teams.groupByTeam([{ name: "Ada", team: "x" }, { name: "Linus", team: "y" }]),
  { "stand-in": ["Ada", "Linus"] },
  "groupByTeam",
);
console.log("both modules use the helper");
