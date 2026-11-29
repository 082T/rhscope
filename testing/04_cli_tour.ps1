# A quick tour of the top-level `rhscope` CLI.
#
# Run from inside the activated venv so the installed `rhscope` entry
# point resolves correctly.

$ErrorActionPreference = "Continue"

function Section($title) {
    Write-Host ""
    Write-Host ("=" * 72) -ForegroundColor Cyan
    Write-Host $title -ForegroundColor Cyan
    Write-Host ("=" * 72) -ForegroundColor Cyan
}

Section "rhscope --version"
rhscope --version

Section "rhscope --help"
rhscope --help

Section "rhscope info --help  (one example subcommand)"
rhscope info --help

Section "rhscope eval --help  (benchmark surface)"
rhscope eval --help

Section "rhscope train-probe --help  (probe training surface)"
rhscope train-probe --help

Write-Host ""
Write-Host "Try next:"
Write-Host "  rhscope info <path-or-hub-id>              inspect a probe's metadata"
Write-Host "  rhscope eval --baseline random --bench <jsonl> --markdown"
Write-Host "  rhscope env-eval --help                    run a base model against CodeShortcutEnv"
