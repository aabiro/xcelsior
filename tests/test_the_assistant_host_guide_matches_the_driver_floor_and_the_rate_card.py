"""The assistant host guide matches the hosts page.

The guide named a driver major on its own, and it told a host to run a
pricing command that does not exist. The major is the one the hosts page
reads, and a host compares its rate with the published rate card.
"""

import re
from pathlib import Path

from ai_assistant import build_ai_system_prompt

_REQUIREMENTS = Path("api/frontend/src/lib/host-setup-requirements.ts")


def test_the_assistant_host_guide_matches_the_driver_floor_and_the_rate_card():
    source = _REQUIREMENTS.read_text(encoding="utf-8")
    major = re.search(r"MIN_NVIDIA_DRIVER_MAJOR = (\d+)", source).group(1)
    prompt = build_ai_system_prompt(
        {"email": "a@example.com", "user_id": "u-1", "role": "provider", "name": "A"}
    )
    assert f"NVIDIA drivers >= {major}" in prompt
    assert f"install a supported NVIDIA driver ({major} or newer)" in prompt
    assert "xcelsior pricing compare" not in prompt
    assert "compare its rate with the published rate card" in prompt
