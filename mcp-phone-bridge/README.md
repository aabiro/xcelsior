# Xcelsior MCP phone bridge (elicitation relay)

Muse's custom-connector client is a headless script: it has no screen, so an
MCP server cannot show the user a native approve/deny card through it. Before
this bridge, the client declared `"capabilities": {}` at initialize, the
Xcelsior server therefore never sent `elicitation/create`, and every approval
fell back to an approval URL the user had to open manually - the main UX
failure of the 2026-12-09 launch test.

This module closes that gap with a file relay:

1. `bin/client.py` declares the elicitation capability at initialize:
   `"elicitation": {"form": {}, "url": {}}` (MCP spec 2025-11-25).
2. During a tool call, the client reads the response stream incrementally
   (plain JSON or SSE). When a server-initiated `elicitation/create` request
   arrives, the client writes it to `bridge/pending/<id>.json` and keeps the
   MCP session open.
3. The hosting agent (Muse in chat) sees the pending file, presents the
   request to the user on their phone - an options card for accept/decline,
   or the link for url mode - and writes the user's answer to
   `bridge/pending/<id>.answer.json`.
4. The client polls for the answer file, posts the JSON-RPC response back on
   the same MCP session, and continues reading the tool call's result.
5. Pending and answer files are deleted once the answer has been relayed.

The same relay covers the URL-elicitation-required error pattern: if a tool
call fails with JSON-RPC error `-32042` (or error data carrying url-mode
elicitations), the client writes a pending file of kind `url_retry`, and when
the answer file confirms completion (`action: "accept"`) it retries the
original call exactly once.

## Relay protocol

### Pending file: `bridge/pending/<id>.json`

Written atomically (temp file + rename) by the client. `<id>` is
`<kind>-<epoch milliseconds>-<counter>`, unique per request within and
across runs. Fields:

```json
{
  "kind": "elicitation",
  "id": "elicitation-1797000000000-1",
  "created_at": 1797000000.0,
  "answer_file": "elicitation-1797000000000-1.answer.json",
  "method": "elicitation/create",
  "rpc_id": 424242,
  "mode": "url",
  "message": "Approve this launch in your browser to continue.",
  "url": "https://xcelsior.ca/dashboard/launch-plans/...",
  "elicitation_id": "mock-elicit-1",
  "requested_schema": null,
  "params": { "...": "the full elicitation/create params, verbatim" }
}
```

For form mode, `url`/`elicitation_id` are null and `requested_schema` holds
the JSON Schema the user's answers must follow; the answer's `content` must
be an object matching it.

For kind `url_retry`, the record instead carries `url` (first URL), `urls`
(all of them), `elicitation_id`, `message`, and `elicitations` (the raw list
from the error's data).

Pending files contain only the elicitation payload - a message, a schema, a
URL. They never contain a credential, a session id, or any header.

### Answer file: `bridge/pending/<id>.answer.json`

Written by the hosting agent, atomically (write a temp file, then rename it
onto the answer name, so the client never reads a half-written answer):

```json
{"action": "accept", "content": {"confirm": true}}
```

- `action`: `"accept"`, `"decline"`, or `"cancel"`. Anything else is treated
  as `"cancel"`.
- `content`: optional, form mode only - the user's answers as an object
  matching the pending file's `requested_schema`. Sent only on `accept`.
- For `url_retry`, `{"action": "accept"}` means "the user completed the
  interaction at the URL"; any other action (or a timeout) means the
  original call is not retried and the client reports the refusal.

### Timeout behaviour

The client waits `--bridge-wait-seconds` (default **600**) for the answer
file. On timeout:

- `elicitation`: the client answers the server with `{"action": "cancel"}`
  and the tool call proceeds to its (normally error) result.
- `url_retry`: the client does not retry and raises an error.

While a call is waiting on an answer, the client's read timeout for that
call is raised to the bridge wait plus 120 seconds, so the long-poll no
longer dies at the old ~45 second limit.

## Operating the bridge (for the hosting agent)

- Run `call-tool` in the background whenever a call might elicit (any call
  that can prepare or execute a launch). Watch `bridge/pending/` for new
  `*.json` files that are not `*.answer.json`.
- For each pending file, read `message` and present it to the user:
  - form mode: show the message and ask the schema's fields; use an options
    card for accept/decline. Collect field values into `content`.
  - url mode: show the message and the `url` as a link. When the user
    confirms they finished at the URL, answer `accept`; if they refuse or
    abandon it, answer `decline`.
  - `url_retry`: same as url mode.
- Write the answer file with the exact name in the pending file's
  `answer_file` field, atomically. Do not edit or delete the pending file;
  the client cleans both up after relaying.
- `--no-elicit` disables the capability declaration and the relay entirely,
  restoring the pre-bridge behaviour (approval URLs in tool results).

## Client changes (bin/client.py)

- Declares `{"elicitation": {"form": {}, "url": {}}}` at initialize unless
  `--no-elicit` is passed.
- Parses tool-call response streams incrementally (plain JSON and SSE) and
  intercepts server-initiated requests: `elicitation/create` is relayed as
  above; any other server request is answered `-32601` (method not
  supported); server notifications are ignored.
- If an elicitation is answered on a plain-JSON response (no stream left to
  read), the client falls back to the standalone GET event stream for the
  call's result.
- New flags: `--no-elicit`, `--bridge-wait-seconds N` (default 600).
- Test hooks (offline testing only): `XCELSIOR_MCP_ENDPOINT` overrides the
  endpoint - plain `http` is accepted only for loopback hosts, and any port
  only on loopback; production keeps the fixed HTTPS endpoint.
  `XCELSIOR_BRIDGE_DIR` overrides the bridge directory. Neither changes a
  production default.
- Unchanged: the credential surrogate mechanism (the client only ever
  attaches an `hsurr:` surrogate; the real key is swapped in by Muse on
  approved egress), redirects stay disabled, and `ALLOWED_TOOLS` semantics
  are untouched.

## Tests (offline)

```text
python3 bridge/tests/run_test.py
```

Standard-library-only mock MCP server (`bridge/tests/mock_server.py`) plus a
scripted answer writer (`bridge/tests/answer_writer.py`) drive the real
client over loopback. Cases:

- `url-elicitation`: SSE stream sends a url-mode `elicitation/create`; the
  pending file appears, the writer answers accept, the server records
  action `accept`, and the tool result completes.
- `form-elicitation`: form mode; the server also receives the answer
  content `{"confirm": true}`.
- `url-elicitation-required-retry`: first call returns error `-32042`; a
  `url_retry` pending file is relayed; the retry succeeds (server saw
  exactly 2 calls).
- `no-elicit-regression`: `--no-elicit` declares `{}` and a plain call
  returns its result unchanged.

Latest run output is kept in `bridge/tests/last-run.txt` (all four pass).
No live call is made by the tests; the only credential material involved is
the inert surrogate, which the mock ignores.

## Status

Implemented and offline-tested 2026-12-09. **Not yet live-tested**: the
current Xcelsior agent key is revoked (HTTP 401), so the first live
elicitation - and whether the production server sends `elicitation/create`
mid-call, the `-32042` pattern, or keeps its approval-URL flow - awaits a
fresh, non-revoked agent key. This copy of the module (client, this README
and the tests) is kept in the Xcelsior repository at `mcp-phone-bridge/`.
