import pytest

from host_profiles import (
    build_host_add_command,
    build_market_list_command,
    get_host_profile,
    validate_job_for_profile,
)


def test_rtx3060_profile_defaults():
    profile = get_host_profile("rtx3060-local")

    assert profile["gpu_model"] == "RTX 3060"
    assert profile["total_vram_gb"] == 12.0
    assert profile["usable_vram_gb"] == 11.0
    # A profile describes the machine; Xcelsior publishes the rate.
    assert not [key for key in profile if "rate" in key]
    assert "worker telemetry" in " ".join(profile["recommended_workloads"])


def test_rtx3060_aliases_resolve():
    assert get_host_profile("3060")["profile_id"] == "rtx3060-local"
    assert get_host_profile("local-dev")["profile_id"] == "rtx3060-local"


def test_unknown_profile_raises_clear_error():
    with pytest.raises(KeyError, match="Unknown host profile"):
        get_host_profile("not-a-gpu")


def test_host_add_command_uses_profile_defaults():
    cmd = build_host_add_command("3060", "tower-server", "100.127.0.4", province="ON")

    assert "--gpu 'RTX 3060'" in cmd
    assert "--vram 12.0" in cmd
    assert "--free-vram 11.0" in cmd
    assert "--rate" not in cmd
    assert "--province ON" in cmd


def test_the_market_command_lists_the_machine_and_names_no_price():
    cmd = build_market_list_command("3060", "tower-server", owner="internal")

    assert "market-list tower-server" in cmd
    assert "--gpu 'RTX 3060'" in cmd
    assert "--price" not in cmd
    assert "--owner internal" in cmd


def test_validate_job_for_profile_accepts_small_job():
    result = validate_job_for_profile("3060", 8, gpu_model="NVIDIA GeForce RTX 3060")

    assert result["fits"] is True
    assert result["reasons"] == []


def test_validate_job_for_profile_rejects_oversized_job():
    result = validate_job_for_profile("3060", 16)

    assert result["fits"] is False
    assert "exceeds usable profile VRAM" in result["reasons"][0]


def test_rtx3060_reference_pricing_available():
    from pricing_reference import get_rate

    # The profile's GPU is priced in the Stripe catalog, under its driver name too.
    assert get_rate("NVIDIA GeForce RTX 3060") > 0
    assert get_rate("NVIDIA GeForce RTX 3060") == get_rate("RTX 3060")
