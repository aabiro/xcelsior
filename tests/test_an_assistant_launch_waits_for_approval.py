"""An assistant launch waits for the same approval as the dashboard.

The tool used to submit a job immediately, so a confirmed chat message
started billed work with no launch plan and no approval link.
"""

import ai_assistant
from control_plane.launch.service import Principal


def test_an_assistant_launch_creates_a_pending_plan_and_no_job(monkeypatch):
    submitted: list = []

    def _submit(**kwargs):
        submitted.append(kwargs)
        return {"job_id": "j-should-not-exist"}

    monkeypatch.setattr("scheduler.submit_job", _submit)

    class _Engine:
        def get_wallet(self, _customer_id):
            return {"balance_cad": 10.0, "status": "active", "grace_until": 0}

    monkeypatch.setattr("billing.get_billing_engine", lambda: _Engine())
    monkeypatch.setattr("routes._deps._require_team_instance_write", lambda _user: None)
    monkeypatch.setattr("routes._deps._effective_billing_customer_id", lambda _user: "cust-team")
    monkeypatch.setattr("routes._deps._canonical_owner_id", lambda _user: "user-1")
    monkeypatch.setattr("routes._deps._user_team_id", lambda _user: "team-1")
    monkeypatch.setattr("routes._deps._snapshot_principals", lambda _user: ("user-1",))
    monkeypatch.setattr(
        "snapshot_image_access.foreign_snapshot_problem", lambda *_args, **_kwargs: None
    )

    seen: dict = {}

    def _preview(request, *, principal, **_kwargs):
        seen["request"] = request
        seen["principal"] = principal
        return {
            "ok": True,
            "plan_id": "plan-1",
            "status": "pending",
            "approval_url": "/dashboard/launch-plans/plan-1",
        }

    monkeypatch.setattr("control_plane.launch.service.preview", _preview)

    result = ai_assistant._tool_launch_job(
        {
            "name": "train",
            "docker_image": "pytorch/pytorch:2.1",
            "gpu_model": "RTX 4090",
            "gpu_count": 1,
            "vram_needed_gb": 24,
        },
        {"user_id": "user-1", "email": "a@example.com"},
    )

    assert submitted == []
    assert "job_id" not in result
    assert result["plan_id"] == "plan-1"
    assert result["status"] == "pending"
    assert result["approval_url"] == "/dashboard/launch-plans/plan-1"
    assert seen["request"]["image"] == "pytorch/pytorch:2.1"
    assert seen["request"]["gpu_model"] == "RTX 4090"
    assert isinstance(seen["principal"], Principal)
    assert seen["principal"].tenant_id == "cust-team"
    assert seen["principal"].team_id == "team-1"
