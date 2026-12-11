"""Checkpoint names are listed only for a job the caller can read.

The tool used to take a job id and list that job's checkpoint directories,
including their server paths, without asking whether the caller owns the job.
"""

from fastapi import HTTPException

import ai_assistant


def test_a_checkpoint_list_for_someone_elses_job_is_refused(monkeypatch):
    def _refuse(_user, _job_id):
        raise HTTPException(status_code=403, detail="Not authorized to access this instance")

    monkeypatch.setattr("routes._deps._check_job_access", _refuse)
    listed: list[str] = []
    monkeypatch.setattr("os.listdir", lambda _path: listed.append(_path) or ["ckpt-job-other-1"])

    result = ai_assistant._tool_list_checkpoints(
        {"job_id": "job-other"},
        {"user_id": "user-1", "email": "a@example.com"},
    )

    assert result == {"error": "Job job-other not found."}
    assert listed == []
