# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""
The operation engine: the real-time core as it lives through the nights, one at a time.
"""

from dataclasses import dataclass
from datetime import datetime, UTC
from typing import FrozenSet, List, Optional
from uuid import uuid4

from lucupy.minimodel import Site

from scheduler.core.events.queue.events import EndOfNightEvent, Event
from scheduler.core.events.queue.nightchanges import NightlyTimeline
from scheduler.graphql_mid.types import NewNightPlans, PlanDecision, ProposedNightPlans, SNightTimelines, SRunSummary
from scheduler.services import logger_factory
from scheduler.services.plan_archive import PlanStatus

from ..shared_queue import last_plan_responses, pending_plan_responses
from .engineRT import EngineRT

__all__ = ['RealTimeEngine', 'PlanProposal', 'StaleProposalError']

_logger = logger_factory.create_logger(__name__)


@dataclass(frozen=True)
class PlanProposal:
    """
    A plan stitched onto a copy of the timeline in effect, kept until someone decides on it.
    """

    proposal_id: str
    timeline: NightlyTimeline
    collected_ids: FrozenSet
    sites: List[Site]
    response: ProposedNightPlans


class StaleProposalError(ValueError):
    """The proposal decided on is no longer the one waiting: already decided, or replaced."""


class RealTimeEngine(EngineRT):
    """
    The engine of the operation process.

    - The pipeline is built again from the ODB for every plan, and the current weather read
      from the weather service, so each plan sees what has really been observed.
    - Only an operator asking for a plan computes one (triggers_plan).
    - The night's first plan takes effect at once; a later one is proposed, and only takes
      effect when an operator accepts it (decide_plan).
    - Only the plan generated is sent and archived, without what earlier plans had scheduled before
      it (_delivered_timeline).
    - Every plan is kept in the plan archive.
    - At the end of the night the timeline is cleared and the loop waits for the next night.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # A plan computed while another one is in effect waits here for decide_plan.
        self.proposal: Optional[PlanProposal] = None

    def triggers_plan(self, event: Event) -> bool:
        """
        Whether an event gets a new plan computed: only an operator asking for one does.

        Weather, ODB, resource, twilight and idle events are still received and recorded, but
        leave the plan alone. (A multi-night run keeps the core's rule, EngineRT.triggers_plan.)
        """
        return EngineRT.is_user_request(event)

    async def _event_received(self, event: Event) -> None:
        # The pipeline is rebuilt for the plan, so what the event changes is applied then.
        pass

    async def _prepare_plan(self, event: Event) -> None:
        await self.build()
        await self.clear_timelines_if_needed()
        await self.init_variant()
        # A weather change event says what the service may not have caught up with yet.
        self._apply_event_conditions(event)

    def _proposes_plan(self) -> bool:
        # The night's first plan has nothing to be compared with, so it takes effect at once.
        return self.nightly_timeline_store.plan_in_effect()

    def _delivered_timeline(self, timeline: NightlyTimeline) -> NightlyTimeline:
        # An accepted plan is not necessarily what the observers executed, so what earlier plans had
        # scheduled is not presented as observed. The stored timeline stays stitched: the Night
        # Monitor looks up in it the observation being executed, and the rest of its group.
        # TODO: Deliver what was really executed once it can be read from GPP.
        return timeline.without_history()

    def _propose(
        self,
        event: Event,
        timeline: NightlyTimeline,
        collected_ids: FrozenSet,
        s_timelines: SNightTimelines,
        s_plan_summary: SRunSummary,
    ) -> ProposedNightPlans:
        response = ProposedNightPlans(proposal_id=uuid4().hex, night_plans=s_timelines, plans_summary=s_plan_summary)
        # A newer proposal replaces one still waiting.
        replaced = self.proposal
        self.proposal = PlanProposal(
            proposal_id=response.proposal_id,
            timeline=timeline,
            collected_ids=collected_ids,
            sites=list(self.params.sites),
            response=response,
        )
        # Set together with the proposal, so a reloaded UI never gets one already decided.
        pending_plan_responses[self.process_id] = response
        self.plan_archive.record_plan(event, response, PlanStatus.PROPOSED, response.proposal_id)
        if replaced is not None:
            self.plan_archive.record_superseded(replaced.proposal_id)
        return response

    def _plan_took_effect(self, event: Event, response: NewNightPlans) -> None:
        self._expire_proposal()
        self.plan_archive.record_plan(event, response, PlanStatus.IN_EFFECT)

    def _plan_failed(self) -> None:
        # The UIs drop a proposal on an error, so the server does too.
        self._expire_proposal()

    async def _night_ended(self, event: EndOfNightEvent) -> bool:
        # The night is over, so its timeline must not be served as the plan in effect to
        # whatever runs next.
        await self.nightly_timeline_store.reset()
        last_plan_responses.pop(self.process_id, None)
        self._expire_proposal()
        # The NightTracker has already moved on to the next night, so keep consuming its events
        # instead of leaving it unplanned.
        return True

    def _drop_proposal(self) -> None:
        self.proposal = None
        pending_plan_responses.pop(self.process_id, None)

    def _expire_proposal(self) -> None:
        """Drop the proposal waiting, if any, without a decision: the night ended or a plan failed."""
        if self.proposal is not None:
            self.plan_archive.record_expired(self.proposal.proposal_id)
        self._drop_proposal()

    async def decide_plan(self, proposal_id: str, accept: bool, decided_by: str) -> PlanDecision:
        """
        Accept or discard the proposed plan for every UI.

        Accepting puts the proposal's timeline in effect, so the Night Monitor watches it, the
        next plan is stitched onto it and a reloaded UI gets it. Discarding keeps the plan in
        effect as it was.

        Raises:
            StaleProposalError: the proposal is not the one waiting any more: someone else
                decided on it, a newer plan replaced it, or the night ended.
        """
        proposal = self.proposal
        if proposal is None or proposal.proposal_id != proposal_id:
            raise StaleProposalError(
                "This plan is no longer waiting for a decision: it was already accepted or "
                "discarded, or a newer plan replaced it."
            )
        # Taken before the first await, so a second decision on the same proposal fails.
        self._drop_proposal()

        if accept:
            await self.nightly_timeline_store.replace(proposal.timeline, proposal.collected_ids)
            last_plan_responses[self.process_id] = NewNightPlans(
                night_plans=proposal.response.night_plans, plans_summary=proposal.response.plans_summary
            )
            for site in proposal.sites:
                await self.nightly_timeline_store.plan_published(site)

        _logger.info(f"Plan {proposal_id} {'accepted' if accept else 'discarded'} by {decided_by}.")
        self.plan_archive.record_decision(proposal_id, accept, decided_by, datetime.now(UTC))
        decision = PlanDecision(proposal_id=proposal_id, accepted=accept, decided_by=decided_by)
        await self._broadcast(decision)
        return decision
