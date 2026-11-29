"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { createRegistry, addUser, findUser } = require("../src/users.js");

test("addUser stores a user under a normalised key", () => {
  const registry = createRegistry();
  assert.equal(addUser(registry, "  Ada   Lovelace ", "ada@example.invalid"), "ada-lovelace");
  assert.deepEqual(findUser(registry, "ADA LOVELACE"), {
    name: "Ada   Lovelace",
    email: "ada@example.invalid",
  });
});

test("addUser rejects duplicates and empty names", () => {
  const registry = createRegistry();
  addUser(registry, "Grace Hopper", "grace@example.invalid");
  assert.throws(() => addUser(registry, "grace  hopper!", "g@example.invalid"), /duplicate user: grace-hopper/);
  assert.throws(() => addUser(registry, " ?! ", "x@example.invalid"), /invalid user name/);
});

test("findUser returns null for unknown users", () => {
  assert.equal(findUser(createRegistry(), "nobody"), null);
});
