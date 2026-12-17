# Event processing: operation and simulation

Operation and simulation run the same engine core: the abstract `EngineRT`
(`scheduler/engine/engineRT.py`). Every event goes through the same loop (`EngineRT.run`) and
the same handler (`EngineRT.handle_event`), and a plan is computed and delivered the same way
(`EngineRT._compute_event_plan`). Each mode has its own subclass, which only fills in the
core's hooks:

- `RealTimeEngine` (`scheduler/engine/realtime_engine.py`): the operation process.
- `MultiNightEngine` (`scheduler/engine/multi_night_engine.py`): a simulation run, driven one
  night at a time by the `MultiNightManager`.

Besides the engine, the modes differ in where the events come from and in who receives the
plans. The server's mode also has a small **profile** (`RealtimeProfile` in
`scheduler/core/builder/modes.py`), read by the operation process and its Night Monitor.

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

    OQ[("RealTimeSchedulerQueue<br/>in arrival order")]
    SQ[("MultiNightSchedulerQueue<br/>ordered by time")]

    NT --> OQ
    EC --> OQ
    UIQ --> OQ
    MNM --> SQ

    subgraph CORE["EngineRT core: RealTimeEngine (operation), MultiNightEngine (simulation)"]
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
    participant Q as RealTimeSchedulerQueue
    participant E as RealTimeEngine.run()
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
            E->>E: proposal expires, wait for the next night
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
    participant Q as MultiNightSchedulerQueue (by time)
    participant E as MultiNightEngine.run()
    participant P as Pipeline (SCP)
    participant A as Plan archive

    UI->>API: simulationWeatherChanges (preview CSV files)
    API-->>UI: each change: night start / new plan / ignored
    UI->>API: runSchedule(dates, nights, programs, weatherChanges)
    API->>R: params, weather changes
    R->>R: private MultiNightEngine,<br/>subscribes to its broadcasts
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

`handle_event` runs for every event in both modes. Each branch is a hook of the core, filled in
differently by each engine.

```mermaid
flowchart TD
    START([Event taken off the queue]) --> RECV["_event_received"]
    RECV -- "RealTimeEngine" --> DECIDE
    RECV -- "MultiNightEngine" --> COND["Apply what the event changes:<br/>a weather change sets its site's conditions.<br/>Morning twilight / end of night:<br/>charge what is left of the plans"]
    COND --> DECIDE

    DECIDE{"triggers_plan"}
    DECIDE -- "RealTimeEngine with<br/>plan_only_on_request" --> REQ{"Operator's request?"}
    DECIDE -- "otherwise (MultiNightEngine)" --> RULES{"Inside the night<br/>of its site?"}
    REQ -- yes --> T[plan]
    REQ -- no --> F[no plan]
    RULES -- "evening twilight, or<br/>start < time < end" --> T
    RULES -- "before the night, morning twilight,<br/>end of night" --> F

    T --> REC1[Record in event history: triggered]
    F --> REC2[Record in event history: not triggered]
    REC2 --> DONE([Nothing to send])

    REC1 --> GATE["_run_gated: wait for the visibility aggregator,<br/>announce plan in progress"]
    GATE --> PREP["_prepare_plan"]
    PREP -- "RealTimeEngine" --> BUILD["build() from the ODB<br/>init_variant() from the weather service<br/>apply the event's weather"]
    PREP -- "MultiNightEngine:<br/>built once, by prepare()" --> SITES
    BUILD --> SITES

    SITES["Sites: the event's own, or all if it has none<br/>Night: current_night"] --> SLOT["Start timeslot per site:<br/>event time, past the ongoing observation"]
    SLOT --> PLAN["_plan"]
    PLAN -- "MultiNightEngine" --> ACC["Charge each site's plan in effect<br/>up to the new start (time accounting)"]
    PLAN -- "RealTimeEngine" --> RT
    ACC --> RT["run_rt in a thread: select + optimize"]
    RT --> STITCH{"_proposes_plan"}
    STITCH -- "RealTimeEngine, a plan<br/>already in effect" --> PROP["_propose: stitch onto a copy,<br/>ProposedNightPlans, archived"]
    STITCH -- "otherwise" --> EFF["Stitch onto the timeline<br/>NewNightPlans"]
    EFF --> TOOK["_plan_took_effect"]
    TOOK -- "RealTimeEngine" --> SAVE[(Plan archive)]
    TOOK -- "MultiNightEngine:<br/>archived once, at the end" --> SEND
    SAVE --> SEND(["run(): broadcast to the subscribers"])
    PROP --> SEND
```

## What each engine does in the core's hooks

| Hook | `RealTimeEngine` (operation) | `MultiNightEngine` (simulation run) |
|---|---|---|
| `_event_received` | Nothing: the pipeline is rebuilt for the plan | Applies a weather change to the pipeline; at a morning twilight or the end of the night, charges what is left of the plans |
| `triggers_plan` | Only an operator's request, while the profile says `plan_only_on_request`; otherwise the core's rule | The core's rule: every event inside a night of its site |
| `_prepare_plan` | Rebuilds the pipeline from the ODB and reads the weather service | Nothing: `prepare()` built it once for every night |
| `_plan` | The core's: `run_rt` | Charges the plan each site gives up, then `run_rt` |
| `_proposes_plan` / `_propose` | Later plans of a night wait for `decidePlan` | Never: each plan takes effect at once |
| `_plan_took_effect` | Expires a waiting proposal, archives the plan | Nothing: the run is archived once, at its end (`night_plans`) |
| `_night_ended` | Clears the timeline, waits for the next night | Keeps the timeline, returns to the `MultiNightManager` |
| `_plan_failed` | Expires a waiting proposal | Nothing |

Only `RealTimeEngine` has `decide_plan`. Only `MultiNightEngine` has `prepare`, `start_night`,
`night_windows` and `night_plans`, which the `MultiNightManager` calls.

## What the profile changes

The profile belongs to the server's mode, OPERATION or SIMULATION, and is read by its
scheduler process. Both modes use the same profile for now. A simulation run does not use it.

| Profile field | Operation | Effect |
|---|---|---|
| `real_time_events` | yes | Night events reach the queue when their time comes, or all at once |
| `plan_only_on_request` | yes | Only an operator's request plans, or every event inside a night |

## Inputs and outputs

| | Operation | Simulation run |
|---|---|---|
| Events from | NightTracker (twilights, end of night), weather / ODB / resource handlers, `scheduleV2` / `onDemandSchedule` | `MultiNightManager`: each site's twilights, the end of night and the weather changes sent with `runSchedule` (previewed with `simulationWeatherChanges`) |
| Queue | `RealTimeSchedulerQueue`, in arrival order | `MultiNightSchedulerQueue`, by time, one night's events at a time |
| Pipeline | Rebuilt from the ODB for every plan, night 0 only | Built once for every night; time accounting carries the progress from plan to plan and night to night |
| Weather | Weather service, read at every plan | Current weather at the start, then each weather change event |
| Plans go to | Every UI subscribed to `queueSchedule("operation")`, and the Night Monitor | The `runSchedule` subscriber alone, one message per plan, then every night's plans |
| Failed plan | `NightPlansError` sent, loop goes on | The same: `NightPlansError` sent, the night goes on |
| Stops | Never (until the server stops) | After the last night, or when the subscriber leaves |
