# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

import pytest


@pytest.mark.asyncio
async def test_version_query_uses_version_file(scheduler_schema, monkeypatch):
    # The version comes from the CI-generated version.py, not the env var.
    monkeypatch.delenv("APP_VERSION", raising=False)

    from scheduler.version import get_app_version

    result = await scheduler_schema.execute("query { version { version } }")
    assert result.errors is None
    assert result.data["version"]["version"] == get_app_version()


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["scheduleV2", "onDemandSchedule"])
async def test_on_demand_fields_fail_cleanly_without_operation_process(scheduler_schema, operation_server, field):
    # An OPERATION server whose process is missing must answer with a clean
    # GraphQL error, not a KeyError/AttributeError crash.
    from unittest.mock import patch

    with patch("scheduler.graphql_mid.schema.process_manager.get_operation_process", return_value=None):
        result = await scheduler_schema.execute("query { %s }" % field)
    assert result.errors is not None
    message = result.errors[0].message
    assert "operation process" in message.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("server_mode", ["SIMULATION", "VALIDATION"])
@pytest.mark.parametrize(
    "request_",
    [
        "query { scheduleV2 }",
        "query { onDemandSchedule }",
        "query { planStatus { state } }",
        "query { buildParameters { programList } }",
        'mutation { decidePlan(proposalId: "p1", accept: true) { accepted } }',
        "mutation { updateBuildParams(buildParamsInput: {}) }",
        'mutation { setProgramSelection(programIds: ["p-1"], selected: false) { deselected } }',
        "mutation { resetProgramSelection { deselected } }",
    ],
)
async def test_only_an_operation_server_serves_operation_requests(scheduler_schema, monkeypatch, server_mode, request_):
    """A SIMULATION (or VALIDATION) server never runs, decides or reconfigures an operation plan,
    even though a SIMULATION server runs the operation pipeline."""
    from unittest.mock import patch

    from scheduler.core.builder import modes
    from scheduler.core.builder.modes import SchedulerModes

    monkeypatch.setattr(modes, "app_mode", SchedulerModes[server_mode])
    with patch("scheduler.graphql_mid.schema.process_manager") as manager:
        result = await scheduler_schema.execute(request_)

    assert result.errors is not None
    assert f"runs in {server_mode} mode" in result.errors[0].message
    assert "OPERATION request" in result.errors[0].message
    manager.get_operation_process.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "subscription",
    [
        'subscription { queueSchedule(scheduleId: "operation") { __typename } }',
        "subscription { planStatusUpdates { state } }",
        "subscription { schedulerEvents { __typename } }",
        "subscription { buildParametersUpdates { programList } }",
        "subscription { programSelectionUpdates { deselected } }",
    ],
)
async def test_a_simulation_server_refuses_operation_subscriptions(scheduler_schema, monkeypatch, subscription):
    from scheduler.core.builder import modes
    from scheduler.core.builder.modes import SchedulerModes

    monkeypatch.setattr(modes, "app_mode", SchedulerModes.SIMULATION)
    sub = await scheduler_schema.subscribe(subscription)
    result = await sub.__anext__() if hasattr(sub, "__anext__") else sub

    assert result.errors is not None
    assert "OPERATION request" in result.errors[0].message
