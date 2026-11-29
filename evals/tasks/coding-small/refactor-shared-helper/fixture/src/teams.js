"use strict";

function teamSlug(name) {
  const slug = name.trim().toLowerCase().replace(/\s+/g, "-").replace(/[^a-z0-9-]/g, "");
  return `team-${slug}`;
}

function groupByTeam(members) {
  const groups = {};
  for (const member of members) {
    const team = member.team.trim().toLowerCase().replace(/\s+/g, "-").replace(/[^a-z0-9-]/g, "");
    if (!groups[team]) {
      groups[team] = [];
    }
    groups[team].push(member.name);
  }
  return groups;
}

module.exports = { teamSlug, groupByTeam };
