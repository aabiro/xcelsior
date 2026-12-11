"""The worker heartbeat exemption is /host, not every path that starts that way."""

from routes._deps import path_is_agent_rate_limit_exempt


def test_hosts_is_rate_limited_and_the_worker_heartbeat_is_not():
    assert path_is_agent_rate_limit_exempt("/host")
    assert path_is_agent_rate_limit_exempt("/host/heartbeat")
    assert path_is_agent_rate_limit_exempt("/agent/poll")
    assert not path_is_agent_rate_limit_exempt("/hosts")
    assert not path_is_agent_rate_limit_exempt("/hosts/check")
