"""A managed serverless run is executed on its own thread. The reconcile task
that dispatches it runs under a database service with serverless write rights;
the thread must keep that service, or the run's completion is written as the
background worker's own role and is refused, leaving the job in progress."""

import threading
from types import SimpleNamespace

from control_plane.db_roles import current_service, service_scope
from serverless.service import ServerlessService


def test_the_run_thread_keeps_the_dispatching_service():
    seen: dict[str, str] = {}
    done = threading.Event()

    def execute(endpoint, job):
        seen["service"] = current_service()
        done.set()

    stub = SimpleNamespace(
        _managed_run_slots=threading.Semaphore(1),
        dispatcher=SimpleNamespace(dispatch_for_endpoint=lambda ep: {"job_id": "sjob-x"}),
        _execute_managed_run=execute,
    )
    with service_scope("billing"):
        job = ServerlessService._dispatch_managed_run(stub, {"endpoint_id": "ep-x"})
    assert job == {"job_id": "sjob-x"}
    assert done.wait(5)
    assert seen["service"] == "billing"
