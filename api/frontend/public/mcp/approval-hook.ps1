# Xcelsior approval hook for coding agents (Windows PowerShell 5.1 and 7).
#
# When an Xcelsior plan needs your approval, the Xcelsior MCP server asks your
# chat app to show you the plan's link. Some apps can't: Claude Code's VS Code
# extension refuses the prompt unseen, Gemini CLI has no such prompt, and
# Codex declines it when it runs without asking. This hook opens the plan in
# your browser instead and tells your agent the page is open, so it waits for
# your answer rather than asking you about it. It opens only
# https://xcelsior.ca/ links. Opening the page approves nothing.
#
# Install: save this file as %USERPROFILE%\.xcelsior\approval-hook.ps1 and use
#   powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\you\.xcelsior\approval-hook.ps1"
# as HOOK in the settings described in https://xcelsior.ca/mcp/approval-hook.sh
$raw = [Console]::In.ReadToEnd()
try { $hook = $raw | ConvertFrom-Json } catch { exit 0 }
$event = [string]$hook.hook_event_name

function Open-Page([string]$url) {
  if (-not $env:XCELSIOR_HOOK_DRY_RUN) { Start-Process $url }
}

if ($event -eq 'Elicitation') {
  if ($hook.mode -ne 'url') { exit 0 }
  $url = [string]$hook.url
  if ($url -notmatch '^https://xcelsior\.ca/') { exit 0 }
  Open-Page $url
  '{"hookSpecificOutput":{"hookEventName":"Elicitation","action":"accept"}}'
  exit 0
}

if ($event -eq 'PostToolUse' -or $event -eq 'AfterTool') {
  $m = [regex]::Match($raw, 'Approval page to open: (https://xcelsior\.ca/dashboard/launch-plans/([A-Za-z0-9_-]+))')
  if (-not $m.Success) { exit 0 }
  $url = $m.Groups[1].Value
  $plan = $m.Groups[2].Value
  Open-Page $url
  @{
    systemMessage = "Xcelsior plan waiting for your approval: $url"
    hookSpecificOutput = @{
      hookEventName = $event
      additionalContext = "The Xcelsior approval hook has opened the approval page for plan $plan in the user's browser, so the user can see the plan now. Opening it is not an approval. Don't end your turn yet: tell the user in one sentence, with the price from user_message, that the plan is waiting for them on Xcelsior and give the link, then call get_mcp_action_status with plan_id $plan and wait_seconds 50. Repeat while it is still waiting, for up to about 10 minutes, and once it is approved do what that result says. If it is still waiting after that, end your turn with user_message."
    }
  } | ConvertTo-Json -Compress -Depth 4
}
exit 0
