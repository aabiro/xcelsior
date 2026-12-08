# Xcelsior approval links for Claude Code (Windows).
#
# When an Xcelsior plan needs your approval, the Xcelsior MCP server asks
# Claude Code to show you its link. Claude Code's VS Code extension cannot show
# that prompt and refuses it unseen. This hook opens the link in your default
# browser instead, in every Claude Code client. It acts only on links to
# https://xcelsior.ca/ sent by the server named "xcelsior"; anything else is
# left to Claude Code. Opening the page approves nothing: you approve or
# decline on the page.
#
# Install:
#   1. Save this file as %USERPROFILE%\.claude\hooks\xcelsior-approval.ps1
#   2. Add to "hooks" in %USERPROFILE%\.claude\settings.json:
#        "Elicitation": [{"matcher": "xcelsior", "hooks": [{"type": "command",
#          "command": "powershell.exe", "args": ["-NoProfile", "-ExecutionPolicy",
#          "Bypass", "-File", "C:\\Users\\<you>\\.claude\\hooks\\xcelsior-approval.ps1"],
#          "timeout": 10}]}]
$request = [Console]::In.ReadToEnd() | ConvertFrom-Json
if ($request.mode -ne "url") { exit 0 }
$url = [string]$request.url
if (-not $url.StartsWith("https://xcelsior.ca/")) { exit 0 }
Start-Process $url
@{ hookSpecificOutput = @{ hookEventName = "Elicitation"; action = "accept" } } | ConvertTo-Json -Compress
