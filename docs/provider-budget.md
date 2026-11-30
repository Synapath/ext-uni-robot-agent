# Persistent provider admission

For terminal-aware planning, expected resource stops and verdict/error
separation, see [terminal lifecycle](terminal-lifecycle.md).

RUA owns model networking, buffering, cancellation, retries and SDK compatibility.
`provider/budget/` adds optional persistent admission to the existing
`ProviderGateway → ModelClient → ModelTransport` path. It accepts native Responses
or Messages passthrough; conversion adapters are rejected for this policy.
Existing gateways without admission retain their previous behavior.

Experiments supply limits, identities and paths, and may add observation validators.
They must not implement another HTTP transport or retry loop. Sol/Fable profiles
preserve the previously frozen experiment price bounds, including cache TTL usage.
These are not a current vendor price catalog or a provider billing guarantee.
Validate pricing/capacity before authorizing another run.

## Ownership and trust

For isolated SDKs, use two RUA gateways with separate duties:

```text
SDK → worker RUA gateway (context + tool delivery identities)
    → trusted RUA gateway (authenticated admission + private key + SQLite)
    → RUA ModelClient/ModelTransport → vendor API
```

The SDK gets a disposable local token. The experiment's sandbox must deny access
to the vendor key and ledger; admission is not an access-control boundary.
Selected protocol headers are forwarded, authentication is injected privately,
and auxiliary routes are rejected. Count/generation attempts share provider traces.
The ledger stores identities and numeric usage, not prompts or credentials.
Attempt logs store paths, request digests, exception types and OS/TLS codes.

## API and lifecycle

Use `provider.budget.Ledger`, `SolLimits`/`DirectSolLimits` or
`FableLimits`/`DirectFableLimits`, and their native budget gates. Claim the episode
once, construct its gate with `forward=None`, then call
`serve_gate(gate, local_token, key_file=private_path, retry_policy=policy)`.
The result is `(service, endpoint)`. Give that endpoint/token to the worker RUA
runtime with worker provider retries disabled. `service.cancel()` interrupts
sockets/backoff; `service.shutdown()` cancels and drains ASGI workers. Close SQLite
only after shutdown completes, never under an active exchange.
For supervised setup, `ledger.claim(id, defer_clock=True)` reserves the single
episode identity without starting its wall clock. Count/generation admission
fails with `episode_clock_not_started` until its trusted owner calls
`ledger.start_clock(id)` after readiness. Activation is atomic and one-shot;
repeated activation, closed episodes or unknown identities cannot reset time or
clear requests/reservations. Ordinary `claim(id)` retains its immediate-clock
behavior. The supervisor must separately bound setup and cleanup, and must not
reuse a wall deadline accumulated during offline debugging.
`ProviderConnection` provides direct count/probe access through the same client;
its caller owns admission. Injecting `gate.forward` is for offline fixtures only.

Set `limits.budget_policy` to `"soft"` (default) or `"hard"` in the experiment
protocol. Both keep one durable call identity, validate model/effort/tools,
enforce the output-token ceiling, wall deadline and request count, and settle
the terminal usage before delivery.

- **Soft** sends one generation while settled spend is strictly below both the
  episode and batch thresholds. It makes no input-count call. The final valid
  response is delivered even when its charge takes the ledger to or past a
  threshold. The next generation is refused, including after restart. Input
  size is checked on return. A lost response or usage outside the supported
  price profile leaves an unpriced call, blocks further dispatch and makes the
  total unknown. The snapshot still reports known `settled_usd`.
- **Hard** first counts input, checks its limit and reserves the most expensive
  allowed input/output combination. Ambiguous usage retains that reservation.
  Select hard explicitly to reopen a historical hard ledger.

An episode at $9.90 with a $10 soft threshold can deliver a $0.25 response
and finish at $10.15. Neither mode replays a generation on ambiguous delivery.

`RetryPolicy(max_retries=3, initial_delay_s=1, backoff_multiplier=2, max_delay_s=8)`
allows three **additional** attempts. Multiplier1 gives fixed delays; N0 disables
retries. Count requests may retry connection/read/write/protocol transport errors.
Generations retry only ConnectError/ConnectTimeout, preserving bytes and the one
reservation. Read/write failures, HTTP statuses and terminal errors are not
replayed. Cancellation and ledger deadlines are checked during backoff.
This mechanism never retries physical tools.

## SDK compatibility and visual context

Native Messages preserve thinking/signatures, tool IDs, cache controls, adaptive
thinking and effort. A custom context policy must declare `wire_formats` containing
`messages`; identity remains the default. `context.messages.project_observations`
projects user evidence and reconstructs messages without rewriting assistant blocks.

`claude_cli_path` selects a CLI and `claude_native_tools=False` excludes native
shell/file tools. SDK retries, automatic memory, tool search, plugins and fallback
are disabled for this controlled route. The pinned CLI MCP output cap is raised
to128000 tokens to preserve observation JSON before context selection. Provider
admission still bounds actual API input; validators must reject any remaining
truncation. `context.image_transport` carries digest-checked SDK placeholders and
restores selected originals before counting/generation. Claude faithful SFT export
remains unsupported; native exchanges and raw tool artifacts are retained.

Codex uses `AgentConfig.codex_sdk_options` (Python API) for restricted runtime,
context and catalog options, owned by `agents/codex/`. Experiments no longer patch
SDK constructors. Do not enable a second SDK retry loop.

## Offline validation

With existing RUA dependencies, from the RUA checkout:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python scripts/validation/provider_budget.py -q
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python scripts/validation/messages_arguments.py -q
```

Synthetic credentials and local HTTP cover both native protocols/authentication,
safe retry phases, single reservation/settlement, deadlines/cancellation, signed
history and unknown-generation retention. SDK mocks prove wire/control compatibility,
not current model access, current billing prices or robot success rates.

Vendor references: [Messages token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting)
and [thinking/tool workflows](https://platform.claude.com/docs/en/build-with-claude/extended-thinking).

The Direct Responses gate supports medium effort for GPT-6.2 Sol and Astra.
Astra requires its own input, output and cached-input ceilings (22, 44 and
0.44 US dollars per million tokens, including the accounting margin). The
standard rate for each Astra token category is four times the corresponding
Sol rate. The Direct Messages gate accepts medium effort for Fable 5.2.
Each transport verifies the effort on the effective request before generation
and the model identity on the terminal response.
