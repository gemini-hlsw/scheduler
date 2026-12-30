# GraphQL Schema Reference

Auto-generated from the Strawberry schema.

## SDL Schema

```graphql
type AvailableProgram {
  id: String!
  refLabel: String!
}

input BuildParametersInput {
  nightTimes: [SiteNightTimesEntry!] = null
  visibilityStart: DateTime = null
  visibilityEnd: DateTime = null
  visibilityNights: Int = null
  programList: [String!] = null
  simulatedNow: DateTime = null
}

type BuildParametersResponse {
  nightTimes: [NightTimesResponse!]
  visibilityStart: DateTime
  visibilityEnd: DateTime
  programList: [String!]
  visibilityNights: Int
  simulatedNow: DateTime
}

input CreateNewScheduleInput {
  startTime: String!
  endTime: String!
  sites: Sites!
  mode: SchedulerModes!
  semesterVisibility: Boolean! = true
  numNightsToSchedule: Int = null
  thesisFactor: Float = 1.1
  power: Int = 2
  metPower: Float = 1
  visPower: Float = 1
  whaPower: Float = 1
  airPower: Float = 0
  programs: [String!] = null
  ranker: RankerName = null
  weatherChanges: [SimWeatherChangeInput!] = null
}

"""Date (isoformat)"""
scalar Date

"""Date with time (isoformat)"""
scalar DateTime

type Event {
  site: Site!
  time: DateTime!
  description: String!
}

type GeneratedPlanNight {
  nightDate: Date!
  planCount: Int!
}

enum GeneratedPlanStatus {
  IN_EFFECT
  PROPOSED
  ACCEPTED
  DISCARDED
  SUPERSEDED
  EXPIRED
}

type GeneratedPlanSummary {
  id: Int!
  createdAt: DateTime!
  mode: String!
  appVersion: String!
  nightDate: Date
  eventType: String!
  eventDescription: String!
  eventTime: DateTime!
  eventSite: String
  status: GeneratedPlanStatus!
  proposalId: String
  decidedBy: String
  decidedAt: DateTime
}

type GroupCoverage {
  key: String!
  expected: Int!
  stored: Int!
  pending: Int!
  missing: Int!
  skipped: Int!
}

"""
The `JSON` scalar type represents JSON values as specified by [ECMA-404](https://ecma-international.org/wp-content/uploads/ECMA-404_2nd_edition_december_2017.pdf).
"""
scalar JSON @specifiedBy(url: "https://ecma-international.org/wp-content/uploads/ECMA-404_2nd_edition_december_2017.pdf")

type Mutation {
  updateBuildParams(buildParamsInput: BuildParametersInput!): String!
  decidePlan(proposalId: String!, accept: Boolean!): PlanDecision!
  setProgramSelection(programIds: [String!]!, selected: Boolean!): ProgramSelection!
  resetProgramSelection: ProgramSelection!
}

type NewNightPlans {
  nightPlans: SNightTimelines!
  plansSummary: SRunSummary!
}

type NewPlansRT {
  nightPlans: SPlans!
}

type NightPlansError {
  error: String!
}

union NightPlansResponse = NewNightPlans | NightPlansError

union NightPlansResponseRT = NewNightPlans | NightPlansError | NewPlansRT | NightPlansWithEvent | ProposedNightPlans | PlanDecision

type NightPlansWithEvent {
  nightPlans: SPlans!
  event: String!
}

input NightTimesInput {
  nightStart: DateTime = null
  nightEnd: DateTime = null
}

type NightTimesResponse {
  site: String!
  start: DateTime
  end: DateTime
}

type ObservationCoverage {
  observationId: String!
  programLabel: String!
  site: String
  targetName: String
  status: ObservationStatus!
  reason: String
}

type ObservationCoveragePage {
  observations: [ObservationCoverage!]!
  total: Int!
  nightDate: Date
  odbReadAt: DateTime
}

enum ObservationStatus {
  STORED
  PENDING
  MISSING
  SKIPPED
}

type PlanDecision {
  proposalId: String!
  accepted: Boolean!
  decidedBy: String!
}

enum PlanState {
  IDLE
  WAITING
  COMPUTING
}

type PlanStatusResponse {
  state: PlanState!
  since: DateTime!
  eventDescription: String
  requestedByUser: Boolean!
  lastFinishedAt: DateTime
  lastDurationSeconds: Float
  lastError: String
}

type ProgramSelection {
  deselected: [String!]!
}

type ProposedNightPlans {
  proposalId: String!
  nightPlans: SNightTimelines!
  plansSummary: SRunSummary!
}

type Query {
  version: Version!
  scheduleV2: String!
  onDemandSchedule: String!
  simulationWeatherChanges(startTime: String!, numNights: Int!, gnCsv: String = null, gsCsv: String = null, alignToRun: Boolean! = false, changes: [SimWeatherChangeInput!] = null): [SimWeatherChange!]!
  planStatus: PlanStatusResponse!
  operationNight: [SiteNight!]!
  availablePrograms(nightDate: Date = null): [AvailableProgram!]!
  visibilityAggregatorStatus: VisibilityAggregatorStatus!
  visibilityCoverage(nightDate: Date = null, refresh: Boolean! = false): VisibilityCoverage!
  observationCoverage(nightDate: Date = null, status: ObservationStatus = null, site: String = null, programLabel: String = null, search: String = null, limit: Int! = 50, offset: Int! = 0, refresh: Boolean! = false): ObservationCoveragePage!
  visibleObservations(site: String!, nightDate: Date = null, limit: Int! = 50, offset: Int! = 0, minRemainingMinutes: Int! = 1): VisibleObservationsPage!
  generatedPlanNights(limit: Int! = 60, mode: String = null): [GeneratedPlanNight!]!
  generatedPlans(nightDate: Date!, mode: String = null): [GeneratedPlanSummary!]!
  generatedPlanContent(planId: Int!): JSON
  buildParameters: BuildParametersResponse!
}

enum RankerName {
  DEFAULT
  ADDITIVE
}

type SAltitudePoint {
  time: DateTime!
  altitude: Float!
}

type SConditions {
  iq: String!
  cc: String!
  wv: String!
  windSpeed: Float
  windDirection: Float
}

type SNightInTimeline {
  nightIndex: Int!
  timeEntriesBySite: [TimelineEntriesBySite!]!
}

type SNightStats {
  planScore: Float!
  nToos: Int!
  completionFraction: JSON!
  programCompletion: JSON!
}

type SNightTimelines {
  nightTimeline: [SNightInTimeline!]!
}

"""ID of an Observation"""
scalar SObservationID

type SPlan {
  site: Site!
  startTime: DateTime!
  endTime: DateTime!
  visits: [SVisit!]!
  nightStats: SNightStats!
  nightConditions: SConditions!
}

type SPlans {
  nightIdx: Int!
  plansPerSite: [SPlan!]!
}

type SRequiredConditions {
  iq: String!
  cc: String!
  sb: String!
  wv: String!
}

type SRunSummary {
  summary: JSON!
  metricsPerBand: JSON!
}

type STimeLossWindow {
  start: DateTime!
  end: DateTime
  lossType: String!
}

type STimelineEntry {
  startTimeSlots: Int!
  event: Event!
  plan: SPlan!
  timelossWindows: [STimeLossWindow!]!
  timestats: STimestats!
}

type STimestats {
  nightLength: Int!
  observed: Int!
  scheduled: Int!
  weather: Int!
  fault: Int!
  closed: Int!
  unscheduled: Int!
}

type SVisit {
  startTime: DateTime!
  endTime: DateTime!
  obsId: SObservationID!
  targets: [String!]!
  atomStartIdx: Int!
  atomEndIdx: Int!
  altitude: [Float!]!
  instrument: String!
  fpu: String!
  disperser: String!
  filters: [String!]!
  requiredConditions: SRequiredConditions!
  obsClass: String!
  score: Float!
  peakScore: Float!
  completion: String!
  atomTimes: [Int!]!
  stepStart: Int
  stepEnd: Int
  band: Int
  exploreUrl: String
  groupId: String
  groupName: String
  visibleWindows: [VisibleInterval!]
  remainingVisibleMinutes: Int
}

type SchedulerEvent {
  id: String!
  receivedAt: DateTime!
  eventType: String!
  sites: [Site!]!
  eventTime: DateTime
  description: String!
  triggeredPlan: Boolean!
}

enum SchedulerModes {
  OPERATION
  SIMULATION
  VALIDATION
}

type SimWeatherChange {
  site: Site!
  time: DateTime!
  localNight: Date
  iq: Float!
  cc: Float!
  wv: Float!
  windDirection: Float!
  windSpeed: Float!
  kind: SimWeatherChangeKind!
  nightIndex: Int
  note: String!
}

input SimWeatherChangeInput {
  site: Site!
  time: DateTime!
  iq: Float!
  cc: Float!
  wv: Float = null
  windDirection: Float! = 0
  windSpeed: Float! = 0
}

"""What a simulation run does with a weather change."""
enum SimWeatherChangeKind {
  START_OF_NIGHT
  NEW_PLAN
  IGNORED
}

enum Site {
  GN
  GS
}

type SiteNight {
  site: Site!
  start: DateTime!
  end: DateTime!
}

input SiteNightTimesEntry {
  site: Site!
  nightTimes: NightTimesInput!
}

"""Depiction of the sites that can be load to the collector"""
scalar Sites

type Subscription {
  runSchedule(newScheduleInput: CreateNewScheduleInput!): NightPlansResponse!
  queueSchedule(scheduleId: String!): NightPlansResponseRT!
  buildParametersUpdates: BuildParametersResponse!
  programSelectionUpdates: ProgramSelection!
  schedulerEvents: SchedulerEvent!
  planStatusUpdates: PlanStatusResponse!
}

type TimelineEntriesBySite {
  site: Site!
  timeEntries: [STimelineEntry!]!
  eveTwilight: DateTime!
  mornTwilight: DateTime!
  nightStart: DateTime
  nightEnd: DateTime
  moonAltitude: [SAltitudePoint!]!
  moonIllumination: Float
  moonWaxing: Boolean
}

type Version {
  version: String!
  changelog: [String!]!
}

type VisibilityAggregatorStatus {
  active: Boolean!
  stale: Boolean!
  holder: String
  startedAt: String
  heartbeatAt: String
  finishedAt: String
  detail: String
  phase: String
  progressCurrent: Int
  progressTotal: Int
  progressUnit: String
  elapsedSeconds: Float
  etaSeconds: Float
}

type VisibilityCoverage {
  nightDate: Date
  odbReadAt: DateTime
  expected: Int!
  stored: Int!
  pending: Int!
  missing: Int!
  skipped: Int!
  isComplete: Boolean!
  pendingKnown: Boolean!
  perProgram: [GroupCoverage!]!
  perSite: [GroupCoverage!]!
}

type VisibleInterval {
  start: DateTime!
  end: DateTime!
}

type VisibleObservation {
  observationId: String!
  site: String!
  targetName: String
  nightDate: Date!
  remainingMinutes: Int!
  remainingMinutesFromNow: Int!
  intervals: [VisibleInterval!]!
}

type VisibleObservationsPage {
  site: String!
  nightDate: Date!
  observations: [VisibleObservation!]!
  total: Int!
  totalRemainingMinutes: Int!
}
```
