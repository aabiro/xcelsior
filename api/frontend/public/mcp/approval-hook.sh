#!/bin/sh
# Xcelsior approval hook for coding agents (macOS, Linux, WSL).
#
# When an Xcelsior plan needs your approval, the Xcelsior MCP server asks your
# chat app to show you the plan's link. Some apps can't: Claude Code's VS Code
# extension refuses the prompt unseen, Gemini CLI has no such prompt, and
# Codex declines it when it runs without asking. This hook opens the plan in
# your browser instead, with a desktop notification, and tells your agent the
# page is open so it waits for your answer rather than asking you about it.
#
# It opens only https://xcelsior.ca/ links: links the server's prompt carries,
# and the "Approval page to open:" line a result carries only when its prompt
# did not reach you (never after you declined). Opening the page approves
# nothing: you approve or decline on the page. It needs no other program.
#
# Install: save this file as ~/.xcelsior/approval-hook.sh, run
#   chmod +x ~/.xcelsior/approval-hook.sh
# and add it to your chat app's hooks, writing the full path of the file (for
# example /home/you/.xcelsior/approval-hook.sh) where HOOK appears:
#
#   Claude Code, ~/.claude/settings.json (Grok Build reads these too):
#     "hooks": {
#       "Elicitation": [{"matcher": "xcelsior", "hooks": [{"type": "command", "command": "HOOK", "timeout": 10}]}],
#       "PostToolUse": [{"matcher": "mcp__xcelsior__.*", "hooks": [{"type": "command", "command": "HOOK", "timeout": 10}]}]
#     }
#   Codex CLI and the Codex app, ~/.codex/hooks.json, then trust it once in /hooks:
#     {"hooks": {"PostToolUse": [{"matcher": "mcp__xcelsior__.*", "hooks": [{"type": "command", "command": "HOOK", "timeout": 10}]}]}}
#   Gemini CLI, ~/.gemini/settings.json:
#     "hooks": {"AfterTool": [{"matcher": "mcp_xcelsior_.*", "hooks": [{"type": "command", "command": "HOOK", "timeout": 10000}]}]}
#
# Keep any hooks the file already has. Windows: https://xcelsior.ca/mcp/approval-hook.ps1
input=$(cat)

event=$(printf '%s' "$input" | grep -o '"hook_event_name" *: *"[A-Za-z]*"' | head -n 1 | sed 's/.*"\([A-Za-z]*\)"$/\1/')

open_page() {
  [ -n "$XCELSIOR_HOOK_DRY_RUN" ] && return 0
  note="Your agent is asking to start a plan. Click to review it and approve or decline."
  # Linux desktops that support it get one notification; clicking it opens the
  # plan with the desktop's permission to come to the front. (A page opened in
  # the background often stays behind other windows, with a second "browser is
  # ready" popup.) The notification stays until it is clicked or closed.
  if command -v notify-send >/dev/null 2>&1 && command -v xdg-open >/dev/null 2>&1 \
    && notify-send --help 2>&1 | grep -q -- '--activation-token-fd'; then
    nohup setsid sh -c '
      token_file=$(mktemp) || exit 0
      choice=$(notify-send -a Xcelsior -u critical -A default="Open the plan" \
        --activation-token-fd=3 "Xcelsior: approval needed" "$1" 3>"$token_file")
      if [ -n "$choice" ]; then
        XDG_ACTIVATION_TOKEN=$(cat "$token_file") xdg-open "$2"
      fi
      rm -f "$token_file"' sh "$note" "$1" >/dev/null 2>&1 &
    return 0
  fi
  for opener in xdg-open open wslview; do
    if command -v "$opener" >/dev/null 2>&1; then
      nohup "$opener" "$1" >/dev/null 2>&1 &
      break
    fi
  done
  if command -v notify-send >/dev/null 2>&1; then
    nohup notify-send -a Xcelsior -u critical "Xcelsior: approve in your browser" "$note" >/dev/null 2>&1 &
  elif command -v osascript >/dev/null 2>&1; then
    osascript -e "display notification \"$note\" with title \"Xcelsior: approve in your browser\"" >/dev/null 2>&1 &
  fi
}

case "$event" in
  Elicitation)
    printf '%s' "$input" | grep -q '"mode" *: *"url"' || exit 0
    url=$(printf '%s' "$input" | grep -o '"url" *: *"https://xcelsior\.ca/[^"\\ ]*"' | head -n 1 | sed 's/^"url" *: *"//; s/"$//')
    [ -n "$url" ] || exit 0
    open_page "$url"
    printf '%s\n' '{"hookSpecificOutput":{"hookEventName":"Elicitation","action":"accept"}}'
    ;;
  PostToolUse | AfterTool)
    url=$(printf '%s' "$input" | grep -o 'Approval page to open: https://xcelsior\.ca/dashboard/launch-plans/[A-Za-z0-9_-]*' | head -n 1 | sed 's/^Approval page to open: //')
    [ -n "$url" ] || exit 0
    plan=${url##*/}
    [ -n "$plan" ] || exit 0
    open_page "$url"
    printf '{"systemMessage":"%s","hookSpecificOutput":{"hookEventName":"%s","additionalContext":"%s"}}\n' \
      "Xcelsior plan waiting for your approval: $url" \
      "$event" \
      "The Xcelsior approval hook has put plan $plan in front of the user: a desktop notification that opens the approval page, or the page itself in their browser. Opening it is not an approval. Don't end your turn yet: tell the user in one sentence, with the price from user_message, that the plan is waiting for them on Xcelsior and give the link, then call get_mcp_action_status with plan_id $plan and wait_seconds 50. Repeat while it is still waiting, for up to about 5 minutes, and once it is approved do what that result says. If it is still waiting after that, end your turn with user_message."
    ;;
esac
exit 0
