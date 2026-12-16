# Event processing: operation and simulation

Operation and simulation run the same engine core (`EngineRT`). Every event goes through the
same loop (`EngineRT.run`) and the same handler (`EngineRT.handle_event`), and a plan is
computed and delivered the same way. The modes differ only in:

- where the events come from;
- the mode's **profile** (`RealtimeProfile` in `scheduler/core/builder/modes.py`), which the
  engine reads instead of checking the mode;
- who receives the plans.

## Overview

```mermaid
flowchart LR
    subgraph OPS["Operation: one long-running process"]
        direction TB
        NT["NightTracker<br/>twilights, end of night"]
        EC["EventConsumer<br/>weather, ODB, resource handlers"]
        UIQ["UI: scheduleV2 / onDemandSchedule<br/>(operator asks for a plan)"]
    end

    subgraph SIM["Simulation: one run per runSchedule request"]
        direction TB
        REQ["UI: runSchedule<br/>dates, nights, programs, weather changes"]
        MNM["MultiNightManager<br/>queues one night's events at a time"]
        REQ --> MNM
    end

    OQ[("SchedulerQueue<br/>in arrival order")]
    SQ[("SchedulerQueue<br/>ordered by time")]

    NT --> OQ
    EC --> OQ
    UIQ --> OQ
    MNM --> SQ

    subgraph CORE["EngineRT: the same core in both modes"]
        direction TB
        RUN["run(): take the next event"]
        HE["handle_event(): apply, record,<br/>account, decide"]
        PLAN["compute_event_plan(): gated by the<br/>aggregator interlock, then plan and stitch"]
        BC["_broadcast(): send the plan<br/>to the process's subscribers"]
        RUN --> HE --> PLAN --> BC --> RUN
    end

    OQ --> RUN
    SQ --> RUN

    BC -- "queueSchedule subscription<br/>(every UI)" --> OUI["Operation tab"]
    BC -- "runSchedule subscription<br/>(this request only)" --> SUI["Simulation tab"]
    PLAN -. "every plan" .-> ARCH[("Plan archive")]
    MNM -. "the whole run, once" .-> ARCH
```

## Operation

One scheduler process lives as long as the server. The Night Monitor feeds the queue as events
happen, and the engine handles them one at a time, night after night.

```mermaid
sequenceDiagram
    autonumber
    participant UI as Operation tab (every UI)
    participant API as GraphQL API
    participant NM as Night Monitor<br/>(NightTracker, EventConsumer)
    participant Q as SchedulerQueue
    participant E as EngineRT.run()
    participant P as Pipeline (SCP)
    participant TS as NightlyTimelineStore
    participant A as Plan archive

    NM->>Q: twilight, end of night (when their time comes)
    NM->>Q: weather change, observation activation, resource events
    UI->>API: scheduleV2 / onDemandSchedule
    API->>Q: OnDemandScheduleEvent(requested_by_user=True)
    UI->>API: subscribe queueSchedule("operation")
    API-->>UI: last plan in effect and pending proposal, if any

    loop every event
        Q->>E: next event (in arrival order)
        E->>E: handle_event: record in the event history
        alt not an operator's request (plan_only_on_request)
            E->>E: recorded only, no plan
        else an operator asked for a plan
            E->>P: build(): Collector rebuilt from the ODB
            E->>P: init_variant(): current weather from the weather service
            E->>TS: start timeslot: event time, pushed past the ongoing observation
            E->>P: run_rt(start, ongoing, night 0)
            alt no plan in effect yet tonight
                E->>TS: stitch, plan takes effect
                E->>A: record IN_EFFECT
                E-->>UI: NewNightPlans (broadcast)
            else a plan is already in effect
                E->>TS: stitch onto a copy
                E->>A: record PROPOSED
                E-->>UI: ProposedNightPlans (broadcast)
                UI->>API: decidePlan(accept / discard)
                API->>TS: accepted: the copy becomes the plan in effect
                API-->>UI: PlanDecision (broadcast)
            end
        end
        opt EndOfNightEvent
            E->>TS: reset: tonight's timeline is not served tomorrow
            E->>E: proposal expires, keep going (continue_after_night_end)
        end
    end
```

## Simulation

Each `runSchedule` request gets its own engine, queue and timeline, and shares nothing with
other runs or with the server's process. The `MultiNightManager` feeds the engine one night at
a time. For each night, the engine behaves as it does in operation, then returns at the end of
the night.

```mermaid
sequenceDiagram
    autonumber
    participant UI as Simulation tab
    participant API as runSchedule subscription
    participant R as run_simulation_plan
    participant M as MultiNightManager
    participant Q as SchedulerQueue (by time)
    participant E as EngineRT.run()
    participant P as Pipeline (SCP)
    participant A as Plan archive

    UI->>API: simulationWeatherChanges (preview CSV files)
    API-->>UI: each change: night start / new plan / ignored
    UI->>API: runSchedule(dates, nights, programs, weatherChanges)
    API->>R: params, weather changes
    R->>R: private EngineRT (SIMULATION_RUN_PROFILE),<br/>subscribes to its broadcasts
    R->>M: run(event, weather changes)
    M->>P: prepare(): build once for every night (ODB read once),<br/>current weather
    M->>M: assign each weather change to a night

    loop every night n
        M->>E: start_night(n)
        M->>Q: evening + morning twilight per site,<br/>the night's weather changes, end of night
        M->>E: run()
        loop every event of the night, by time
            Q->>E: next event
            E->>P: weather change: set the site's conditions
            E->>E: record in the event history
            alt inside the site's night (or its evening twilight)
                E->>P: charge the site's previous plan up to now
                E->>P: run_rt(start, ongoing, night n)
                E->>E: stitch the event's sites, plan in effect at once
                E-->>R: NewNightPlans (broadcast), nights so far
                R-->>UI: NewNightPlans
            else before the night (e.g. a weather change)
                E->>E: conditions set, no plan
            else morning twilight / end of night
                E->>P: charge what is left of the site's plan
            end
        end
        E-->>M: returns on EndOfNightEvent
    end

    M->>A: record the whole run once (IN_EFFECT)
    M-->>R: every night's plans and summary
    R-->>UI: NewNightPlans (final), then the subscription completes
```

## One event, step by step

`handle_event` runs for every event in both modes. The profile decides each branch.

```mermaid
flowchart TD
    START([Event taken off the queue]) --> APPLY{"rebuild_on_every_plan?"}
    APPLY -- "no (simulation)" --> COND["Apply what the event changes:<br/>a weather change sets its site's conditions"]
    APPLY -- "yes (operation)" --> DECIDE
    COND --> DECIDE

    DECIDE{"triggers_plan"}
    DECIDE -- "plan_only_on_request (operation)" --> REQ{"Operator's request?"}
    DECIDE -- "otherwise (simulation)" --> RULES{"Inside the night<br/>of its site?"}
    REQ -- yes --> T[plan]
    REQ -- no --> F[no plan]
    RULES -- "evening twilight, or<br/>start < time < end" --> T
    RULES -- "before the night, morning twilight,<br/>end of night" --> F

    T --> REC1[Record in event history: triggered]
    F --> REC2[Record in event history: not triggered]

    REC1 --> GATE
    REC2 --> ENDN2{"Night over?<br/>(simulation only)"}
    ENDN2 -- "morning twilight /<br/>end of night" --> CHARGE["Charge what is left of the plans"]
    ENDN2 -- no --> DONE([Nothing to send])
    CHARGE --> DONE

    GATE["_run_gated: wait for the visibility aggregator,<br/>announce plan in progress"] --> REB{"rebuild_on_every_plan?"}
    REB -- "yes (operation)" --> BUILD["build() from the ODB<br/>init_variant() from the weather service<br/>apply the event's weather"]
    REB -- "no (simulation)" --> SITES
    BUILD --> SITES

    SITES["Sites: the event's own, or all if it has none<br/>Night: current_night"] --> SLOT["Start timeslot per site:<br/>event time, past the ongoing observation"]
    SLOT --> PREV{"rebuild_on_every_plan?"}
    PREV -- "no (simulation)" --> ACC["Charge each site's plan in effect<br/>up to the new start (time accounting)"]
    PREV -- "yes (operation)" --> RT
    ACC --> RT["run_rt in a thread: select + optimize"]
    RT --> STITCH{"propose_replans and<br/>a plan already in effect?"}
    STITCH -- "yes (operation, later plans)" --> PROP["Stitch onto a copy<br/>ProposedNightPlans"]
    STITCH -- "no" --> EFF["Stitch onto the timeline<br/>NewNightPlans"]
    PROP --> ARC{"archive_every_plan?"}
    EFF --> ARC
    ARC -- "yes (operation)" --> SAVE[(Plan archive)]
    ARC -- "no (simulation)" --> SEND
    SAVE --> SEND(["run(): broadcast to the subscribers"])
```

## What the profile changes

| Profile field | Operation | Simulation run | Effect |
|---|---|---|---|
| `real_time_events` | yes | no | Night events reach the queue when their time comes, or all at once |
| `plan_only_on_request` | yes | no | Only an operator's request plans, or every event inside a night |
| `continue_after_night_end` | yes | no | After the end of the night the loop waits for the next one, or returns to the `MultiNightManager` |
| `rebuild_on_every_plan` | yes | no | The pipeline is rebuilt from the ODB for every plan, or built once with each plan a site gives up charged by time accounting |
| `propose_replans` | yes | no | Later plans wait for `decidePlan`, or take effect at once |
| `keep_timeline_after_night` | no | yes | The timeline is cleared at the end of the night, or kept so each plan sent carries the nights before it |
| `archive_every_plan` | yes | no | Every plan is archived, or the whole run once at its end |

## Inputs and outputs

| | Operation | Simulation run |
|---|---|---|
| Events from | NightTracker (twilights, end of night), weather / ODB / resource handlers, `scheduleV2` / `onDemandSchedule` | `MultiNightManager`: each site's twilights, the end of night and the weather changes sent with `runSchedule` (previewed with `simulationWeatherChanges`) |
| Queue | `SchedulerQueue()`, in arrival order | `SchedulerQueue(time_ordered=True)`, one night's events at a time |
| Pipeline | Rebuilt from the ODB for every plan, night 0 only | Built once for every night; time accounting carries the progress from plan to plan and night to night |
| Weather | Weather service, read at every plan | Current weather at the start, then each weather change event |
| Plans go to | Every UI subscribed to `queueSchedule("operation")`, and the Night Monitor | The `runSchedule` subscriber alone, one message per plan, then every night's plans |
| Failed plan | `NightPlansError` sent, loop goes on | The same: `NightPlansError` sent, the night goes on |
| Stops | Never (until the server stops) | After the last night, or when the subscriber leaves |
