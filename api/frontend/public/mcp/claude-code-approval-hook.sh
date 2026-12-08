#!/bin/sh
# Xcelsior approval links for Claude Code (macOS and Linux).
#
# When an Xcelsior plan needs your approval, the Xcelsior MCP server asks
# Claude Code to show you its link. Claude Code's VS Code extension cannot show
# that prompt and refuses it unseen. This hook opens the link in your default
# browser instead, with a desktop notification, in every Claude Code client.
# It acts only on links to https://xcelsior.ca/ sent by the server named
# "xcelsior"; anything else is left to Claude Code. Opening the page approves
# nothing: you approve or decline on the page.
#
# Install:
#   1. Save this file as ~/.claude/hooks/xcelsior-approval.sh and run
#      chmod +x ~/.claude/hooks/xcelsior-approval.sh   (it needs jq)
#   2. Add to "hooks" in ~/.claude/settings.json, with your home directory
#      in place of $HOME:
#        "Elicitation": [{"matcher": "xcelsior", "hooks": [{"type": "command",
#          "command": "$HOME/.claude/hooks/xcelsior-approval.sh", "timeout": 10}]}]
# Windows: https://xcelsior.ca/mcp/claude-code-approval-hook.ps1
input=$(cat)
[ "$(printf '%s' "$input" | jq -r '.mode // "form"')" = "url" ] || exit 0
url=$(printf '%s' "$input" | jq -r '.url // empty')
case "$url" in
  https://xcelsior.ca/*) ;;
  *) exit 0 ;;
esac
message=$(printf '%s' "$input" | jq -r '.message // "Approve the plan in your browser."')

if [ -z "$XCELSIOR_HOOK_DRY_RUN" ]; then
  if command -v xdg-open >/dev/null 2>&1; then
    nohup xdg-open "$url" >/dev/null 2>&1 &
  elif command -v open >/dev/null 2>&1; then
    nohup open "$url" >/dev/null 2>&1 &
  else
    exit 0
  fi
  if command -v notify-send >/dev/null 2>&1; then
    nohup notify-send -a Xcelsior -u critical "Xcelsior: approve in your browser" "$message" >/dev/null 2>&1 &
  elif command -v osascript >/dev/null 2>&1; then
    osascript -e 'on run argv' -e 'display notification (item 1 of argv) with title "Xcelsior: approve in your browser"' -e 'end run' "$message" >/dev/null 2>&1 &
  fi
fi
printf '%s\n' '{"hookSpecificOutput":{"hookEventName":"Elicitation","action":"accept"}}'
