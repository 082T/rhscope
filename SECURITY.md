# Security policy

## Supported versions

| Version    | Supported          |
| ---------- | ------------------ |
| 0.1.x      | :white_check_mark: |

## Reporting a vulnerability

Please do **not** open a public GitHub issue for security
vulnerabilities. Instead:

1. Email the maintainers privately (address TBD once the repository
   is published) with a subject line starting with `[security]`.
2. Include a minimal reproduction, the affected rhscope version, and
   any relevant environment details.
3. You will receive an acknowledgement within seven days. Fixes for
   confirmed vulnerabilities land in a patch release with credit to
   the reporter unless you request otherwise.

## Scope

rhscope executes **untrusted Python code** in two places:

- `rhscope.sandbox.run_python(...)` - both the `subprocess` and
  `docker` backends.
- `rhscope.envs.code_shortcut.CodeWithIncompleteTests` - which calls
  into the sandbox.

Vulnerabilities to report include but are not limited to:

- Sandbox escapes that let the executed code read, write, or exfiltrate
  data outside the intended temp directory.
- Timing or resource-limit bypasses that allow a crafted response to
  stall or OOM the host.
- Any code path that executes response text outside the sandbox.

**Known limitation.** The `subprocess` backend is not a security
boundary - it provides best-effort isolation via `-I` isolated mode and
POSIX resource limits, and the documentation says so. The `docker`
backend with the hardened defaults (`--network=none`,
`--read-only`, `--cap-drop=ALL`, `--user 65534:65534`,
`--security-opt=no-new-privileges`) is substantially stronger but not
a formal security guarantee - container escapes exist. See
[`docs/limitations.md`](docs/limitations.md#code-execution-sandbox)
for the full caveat list.

## Supply-chain

We do not pin runtime dependencies to specific versions to stay
compatible with Hugging Face's rapidly-moving ecosystem. If a specific
dependency version is vulnerable, we accept CVE reports via the same
channel and release a patch pinning the minimum safe version.
