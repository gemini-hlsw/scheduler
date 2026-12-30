export type Theme = "light" | "dark";

export interface NightPlanType {
  nightIndex: number;
  timeEntriesBySite: TimeEntriesBySite[];
}

export interface RtPlanType {
  nightIdx: number;
  plansPerSite: PlanPerSite[];
}

export interface PlanPerSite {
  endTime: string;
  site: string;
  startTime: string;
  visits: Visit[];
  nightConditions: NightConditions;
  nightStats: NightStats;
}

export interface TimeStats {
  nightLength: number;
  observed: number;
  scheduled: number;
  weather: number;
  fault: number;
  closed: number;
  unscheduled: number;
}

// The night the operation server computes its plans for, at one site (UTC).
export interface SiteNight {
  site: string;
  start: string;
  end: string;
}

export interface AltitudePoint {
  time: string;
  altitude: number;
}

export interface TimeEntriesBySite {
  site: string;
  eveTwilight: string;
  mornTwilight: string;
  // The custom start and end of night, if the night does not run between the twilights.
  nightStart?: string | null;
  nightEnd?: string | null;
  // Degrees, every 5 minutes from an hour before evening twilight to an hour
  // after morning twilight.
  moonAltitude?: AltitudePoint[];
  // At the middle of the night: lit fraction, 0 (new) to 1 (full).
  moonIllumination?: number | null;
  moonWaxing?: boolean | null;
  timeEntries: TimeEntryType[];
}

export interface TimeEntryType {
  startTimeSlots: number;
  event: Event;
  plan: Plan;
  timelossWindows: TimeLossWindow[];
  timestats: TimeStats;
}

export interface TimeLossWindow {
  start: string;
  end?: string | null | undefined;
  lossType: string;
}

export interface Event {
  time: string;
  site: string;
  description: string;
}

export interface Plan {
  startTime: string;
  visits: Visit[];
  nightStats: NightStats;
  nightConditions?: NightConditions;
}

export interface NightConditions {
  cc: string;
  iq: string;
  wv: string;
  // Only for the weather a plan was made for.
  windSpeed?: number | null; // m/s
  windDirection?: number | null; // degrees
}

export interface RequiredConditions extends NightConditions {
  sb: string;
}

export interface Visit {
  obsId: string;
  targets: string[];
  endTime: string;
  altitude: number[];
  atomEndIdx: number;
  atomStartIdx: number;
  stepStart?: number;
  stepEnd?: number;
  startTime: string;
  instrument: string;
  fpu: string;
  disperser: string;
  filters: string[];
  score: number;
  completion: string;
  atomTimes: number[];
  obsClass: string;
  // Program band, 1 to 4; null when the observation has none.
  band?: number | null;
  peakScore: number;
  requiredConditions: RequiredConditions;
  // The observation's page in Explore; null when it is not an ODB observation.
  exploreUrl?: string | null;
  // The consecutive AND group the visit belongs to; null when scheduled on its own.
  // Visits sharing a groupId have to be done together.
  groupId?: string | null;
  groupName?: string | null;
  // When the observation is allowed to be observed this night (sky brightness, airmass /
  // hour angle, timing windows), in UTC; null when the backend had no target info.
  visibleWindows?: { start: string; end: string }[] | null;
  // Visible minutes left in the night from the visit's start.
  remainingVisibleMinutes?: number | null;
}

export interface NightStats {
  planScore: number;
  nToos: number;
  completionFraction: number[];
  programCompletion: { [key: string]: number };
}

export interface RunSummary {
  summary: { [key: string]: number[] };
  metricsPerBand: { [key: string]: number };
}
