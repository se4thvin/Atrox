# First run

This page takes you from an installed `atrox` to a finished task in about five
minutes (plus a one-time sandbox image build). It assumes Docker is running.

## 1. Start a model server

ATROX talks to any server with an OpenAI-compatible `/v1/chat/completions`
endpoint. The default address is `http://localhost:1234/v1`, LM Studio's.

### LM Studio

1. Download a model that is good at tool calls. ATROX is tuned on Qwen3.x models
   (for example a 27B model at Q4 on a 24 GB GPU); smaller models work, with lower
   pass rates.
2. Load it with a context length of at least **32,768** tokens; **49,152** is the
   default ATROX budgets for.
3. Start the local server (Developer tab, or `lms server start`). It listens on
   port 1234.

The settings that matter for speed and stability (KV cache quantisation, one
parallel slot, no idle unloading) are in [Local models](local-models.md#lm-studio).

### llama-server

```bash
llama-server -m model.gguf --jinja -fa on -c 49152 \
  -ctk q8_0 -ctv q8_0 --parallel 1 --cache-reuse 0 -ngl 99 --port 8080
```

and point ATROX at it, once in `~/.atrox/config.toml`:

```toml
[provider]
base_url = "http://localhost:8080/v1"
```

or per run with `--base-url http://localhost:8080/v1`. Why these flags:
[Local models](local-models.md#llama-server).

### A hosted API instead

```bash
export ANTHROPIC_API_KEY=...          # PowerShell: $env:ANTHROPIC_API_KEY = "..."
atrox --provider anthropic --model claude-haiku-5-5 doctor
```

Any OpenAI-compatible service works the same way; name the environment variable
that holds the key (never the key itself):

```toml
[provider]
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"
model = "qwen/qwen3-coder"
```

## 2. Check the setup

```bash
cd your-project
atrox trust       # only for a project of your own (see below)
atrox doctor
```

`atrox trust` tells ATROX that the project is yours. Without it, ATROX treats the
directory as someone else's and every session there starts *tainted* (section 3
says what that changes). Leave a repository you cloned from someone else untrusted.

```text
[ ok ] config             valid; guardrails on (permission mode default)
[ ok ] docker             daemon 29.9.3, compose 5.7.0
[ ok ] sandbox image      atrox-sandbox:latest
[ ok ] model server       http://localhost:1234/v1 answers
[ ok ] model              qwen3.8-27b (profile qwen3, loaded, context 49152)
...
Ready.
```

A missing sandbox image is not an error: it is built on first use. Anything marked
`warn` or `fail` comes with a hint; see [Troubleshooting](troubleshooting.md).

## 3. Run one task

```bash
atrox -p "create hello.py that prints hello, run it, and tell me the output"
```

The first run builds the sandbox image (a few minutes, once) and starts a container
for this project. Then:

```text
session ses_01M8MADMSPPY6VYDN3SQ45JR28 | qwen3.8-27b | profile qwen3
> write hello.py
  ok (0.4 s)
  | Created hello.py: 1 lines, 15 bytes.
> bash python3 hello.py
  ok (0.2 s, exit 0)
  | hello
Created `/workspace/hello.py` with `print("hello")` and ran it with `python3`. ...
-- done: 3 steps, 10,660 in / 293 out tokens, 127.2 s
```

`hello.py` is now in your directory: the project is mounted into the container at
`/workspace`, and every command ran inside the container.

In a directory you have not trusted, you will also see a warning that the workspace
**is not trusted**. That is deliberate: ATROX treats every repository as someone
else's until you say otherwise. In an untrusted workspace the session starts
*tainted*, so the outward-facing actions ATROX recognises (pushes, HTTP writes, MCP
tools ...) need a person's approval every time (with `-p`, where nobody can answer,
they are denied), and memory writes wait in an inbox. This is a tripwire, not a
wall: the sandbox network is open by default ([Sandbox](sandbox.md#network)). If
this is your own project, run `atrox trust` and start again. See
[Permissions and guardrails](safety.md#trusting-a-project).

## 4. Work interactively

```bash
atrox
```

opens the [terminal UI](tui.md) in the current directory. Type a task and press
Enter. While the agent works, Enter steers it, Tab queues a follow-up and Esc
interrupts. File edits ask for approval in the default mode; answer `1` to allow
once or `2` then `y` to allow for the session. `/help` lists everything.

## 5. Take something back

Every write step is snapshotted first:

```bash
atrox undo                 # the last write step
atrox rewind 3             # the last three
atrox snapshots list
```

## Next

- Continue a session: `atrox --continue` (TUI) or `atrox --continue -p "now add a test"`.
- Tune the model server: [Local models](local-models.md).
- Long tasks that span sessions: [Goals](goals.md).
- Everything configurable: [Configuration](configuration.md).
