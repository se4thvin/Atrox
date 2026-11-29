This small Node.js project (CommonJS, no dependencies) has the same name-normalising expression copied four times: twice in `src/users.js` and twice in `src/teams.js`.

Refactor it:

- create `src/normalize.js` that exports a function `normalizeName(name)` containing that logic;
- make `src/users.js` and `src/teams.js` use `normalizeName` instead of their own copies.

Behaviour must not change and the public exports of the two modules stay the same. The tests (`npm test`, which runs `node --test`) pass now and must still pass afterwards.
