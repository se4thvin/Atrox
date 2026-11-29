"use strict";

function createRegistry() {
  return new Map();
}

function addUser(registry, name, email) {
  const key = name.trim().toLowerCase().replace(/\s+/g, "-").replace(/[^a-z0-9-]/g, "");
  if (key === "") {
    throw new Error("invalid user name");
  }
  if (registry.has(key)) {
    throw new Error(`duplicate user: ${key}`);
  }
  registry.set(key, { name: name.trim(), email });
  return key;
}

function findUser(registry, name) {
  const key = name.trim().toLowerCase().replace(/\s+/g, "-").replace(/[^a-z0-9-]/g, "");
  return registry.get(key) ?? null;
}

module.exports = { createRegistry, addUser, findUser };
