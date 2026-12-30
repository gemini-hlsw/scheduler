import { useState } from "react";
import { AltitudePoint, TimeEntryType, Visit } from "../../types";
import AltAzPlot from "../SchedulerPlot/SchedulerPlot";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { cn } from "@/lib/utils";
import { ObsClassBadge } from "./ObsClassBadge";
import { GroupBadge, planGroupIds } from "./GroupBadge";
import { ObsIdLink } from "./ObsIdLink";
import {
  createVisitHoverStore,
  useIsVisitHovered,
  VisitHoverStore,
} from "./visitHover";
import { FaCheck, FaChevronDown, FaChevronRight } from "react-icons/fa";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { AiOutlineLoading3Quarters } from "react-icons/ai";
import { IoHourglassOutline } from "react-icons/io5";
import NightPlanSummary from "./NightPlanSummary";
import { VisibleWindows } from "./VisibleWindows";
import { formatMinutes } from "../Visibility/format";

function VisitRow({
  visit,
  visitIndex,
  hoverStore,
  site,
  state,
  groupIds,
  beingExecuted = false,
  drawTopBorder = false,
  drawBotBorder = false,
}: {
  visit: Visit;
  /** Its index in the plan's visits, as the plot numbers them. */
  visitIndex: number;
  hoverStore: VisitHoverStore;
  site: string;
  state: string;
  groupIds: string[];
  beingExecuted?: boolean;
  drawTopBorder?: boolean;
  drawBotBorder?: boolean;
}) {
  const tz = site === "GN" ? "Pacific/Honolulu" : "America/Santiago";

  function fractionToPercentage(fraction: string): number {
    const parts = fraction.split("/");
    if (parts.length !== 2) {
      throw new Error("Invalid fraction format");
    }
    const numerator = parseFloat(parts[0]);
    const denominator = parseFloat(parts[1]);
    if (denominator === 0) {
      throw new Error("Denominator cannot be zero");
    }
    const percentage = (numerator / denominator) * 100;

    return percentage;
  }

  const formatScore = (score: number) => {
    return score.toFixed(2);
  };

  const scoreBodyTemplate = (visit: Visit) => {
    return formatScore(visit.score);
  };
  const peakScoreBodyTemplate = (visit: Visit) => {
    return formatScore(visit.peakScore);
  };

  const obsCompletionBodyTemplate = (visit: Visit) => {
    return `${visit.completion} (${fractionToPercentage(
      visit.completion,
    ).toFixed(0)}%)`;
  };

  const hovered = useIsVisitHovered(hoverStore, visitIndex);

  let icon = null;
  switch (state) {
    case "executed":
      icon = <FaCheck className="text-green-500" />;
      break;
    case "executing":
      icon = (
        <AiOutlineLoading3Quarters className="animate-spin text-yellow-500" />
      );
      break;
    case "scheduled":
      icon = <IoHourglassOutline className="text-yellow-500" />;
      break;
    default:
      icon = null;
  }

  return (
    <TableRow
      key={visit.startTime}
      className={cn(
        beingExecuted
          ? "dark:bg-blue-700/50 bg-blue-400/50"
          : "odd:bg-black/10 dark:odd:bg-white/10",
        beingExecuted
          ? "hover:dark:bg-blue-400/50 hover:bg-blue-700/50"
          : "dark:hover:bg-white/30 hover:bg-black/30",
        "*:p-0 *:px-2",
        drawTopBorder ? "*:border-t-2 *:border-t-blue-500" : "",
        drawBotBorder ? "*:border-b-2 *:border-b-blue-500" : "",
        // Hovered here or in the plot. Important, to win over the row stripes.
        hovered && "bg-amber-300/60! dark:bg-amber-500/40!",
      )}
      onMouseEnter={() => hoverStore.set(visitIndex)}
      onMouseLeave={() => hoverStore.set(null)}
    >
      <TableCell>{icon}</TableCell>
      <TableCell>
        <ObsIdLink obsId={visit.obsId} exploreUrl={visit.exploreUrl} />
      </TableCell>
      <TableCell>{visit.targets.join(", ")}</TableCell>
      <TableCell>
        <ObsClassBadge obsClass={visit.obsClass} />
      </TableCell>
      <TableCell>
        <GroupBadge groupId={visit.groupId} groupIds={groupIds} />
      </TableCell>
      <TableCell className="text-center">{visit.band ?? "—"}</TableCell>
      <TableCell>
        {new Date(visit.startTime).toLocaleString("en-UK", {
          timeZone: tz,
        })}
      </TableCell>
      <TableCell className="font-mono">
        <VisibleWindows windows={visit.visibleWindows} timeZone={tz} />
      </TableCell>
      <TableCell className="whitespace-nowrap">
        {formatMinutes(visit.remainingVisibleMinutes)}
      </TableCell>
      <TableCell>{visit.atomStartIdx}</TableCell>
      <TableCell>{visit.atomEndIdx}</TableCell>
      <TableCell>{visit.stepStart}</TableCell>
      <TableCell>{visit.stepEnd}</TableCell>
      <TableCell>{visit.instrument}</TableCell>
      <TableCell>{visit.fpu}</TableCell>
      <TableCell>{visit.disperser}</TableCell>
      <TableCell>{visit.filters}</TableCell>
      <TableCell>{visit.requiredConditions.cc}</TableCell>
      <TableCell>{visit.requiredConditions.iq}</TableCell>
      <TableCell>{visit.requiredConditions.wv}</TableCell>
      <TableCell>{visit.requiredConditions.sb}</TableCell>
      <TableCell>{obsCompletionBodyTemplate(visit)}</TableCell>
      <TableCell>{peakScoreBodyTemplate(visit)}</TableCell>
      <TableCell>{scoreBodyTemplate(visit)}</TableCell>
    </TableRow>
  );
}

export default function RealTimeEntry({
  timeEntry,
  mornTwilight,
  eveTwilight,
  nightStart,
  nightEnd,
  moonAltitude,
  moonIllumination,
  moonWaxing,
  site,
  plotHeight,
  tablesOpen,
  onTablesOpenChange,
}: {
  timeEntry: TimeEntryType;
  mornTwilight: string;
  eveTwilight: string;
  nightStart?: string | null;
  nightEnd?: string | null;
  moonAltitude?: AltitudePoint[];
  moonIllumination?: number | null;
  moonWaxing?: boolean | null;
  site: string;
  plotHeight?: number;
  /**
   * When given, the observation tables can be collapsed with a toggle and
   * this says whether they are shown. When not given they are always shown.
   */
  tablesOpen?: boolean;
  onTablesOpenChange?: (open: boolean) => void;
}) {
  function parseToVisitForPlot(visits: Visit[]) {
    return visits.map((visit: Visit) => ({
      startDate: new Date(visit.startTime),
      endDate: new Date(visit.endTime),
      yPoints: visit.altitude,
      label: visit.obsId,
      instrument: visit.instrument,
      obsClass: visit.obsClass,
      atomTimes: visit.atomTimes,
    }));
  }

  const [hoverStore] = useState(createVisitHoverStore);

  if (!timeEntry || !timeEntry.plan) return <div>No plan found</div>;

  const eventTime = new Date(timeEntry.event.time);
  const executedVisits = [];
  const beingExecutedVisits = [];
  const scheduledVisits = [];
  const visitRows = [];
  const groupIds = planGroupIds(timeEntry.plan.visits);
  const visitIndex = new Map(timeEntry.plan.visits.map((v, i) => [v, i]));

  for (const visit of timeEntry.plan.visits) {
    if (new Date(visit.endTime) < eventTime) {
      executedVisits.push(visit);
    } else if (new Date(visit.startTime) > eventTime) {
      scheduledVisits.push(visit);
    } else {
      beingExecutedVisits.push(visit);
    }
  }

  for (let i = 0; i < executedVisits.length; i++) {
    if (i === executedVisits.length - 1) {
      visitRows.push(
        <VisitRow
          key={`executed-visit-${i}`}
          visit={executedVisits[i]}
          visitIndex={visitIndex.get(executedVisits[i])!}
          hoverStore={hoverStore}
          groupIds={groupIds}
          site={site}
          state="executed"
          drawBotBorder={beingExecutedVisits.length === 0}
        />,
      );
    } else {
      visitRows.push(
        <VisitRow
          key={`executed-visit-${i}`}
          visit={executedVisits[i]}
          visitIndex={visitIndex.get(executedVisits[i])!}
          hoverStore={hoverStore}
          groupIds={groupIds}
          site={site}
          state="executed"
        />,
      );
    }
  }

  for (let i = 0; i < beingExecutedVisits.length; i++) {
    visitRows.push(
      <VisitRow
        key={`current-visit-${i}`}
        visit={beingExecutedVisits[i]}
        visitIndex={visitIndex.get(beingExecutedVisits[i])!}
        hoverStore={hoverStore}
        groupIds={groupIds}
        site={site}
        state="executing"
        beingExecuted={true}
      />,
    );
  }

  for (let i = 0; i < scheduledVisits.length; i++) {
    if (i === 0) {
      visitRows.push(
        <VisitRow
          key={`scheduled-visit-${i}`}
          visit={scheduledVisits[i]}
          visitIndex={visitIndex.get(scheduledVisits[i])!}
          hoverStore={hoverStore}
          groupIds={groupIds}
          site={site}
          state="scheduled"
          drawTopBorder={
            beingExecutedVisits.length === 0 && executedVisits.length === 0
          }
        />,
      );
    } else {
      visitRows.push(
        <VisitRow
          key={`scheduled-visit-${i}`}
          visit={scheduledVisits[i]}
          visitIndex={visitIndex.get(scheduledVisits[i])!}
          hoverStore={hoverStore}
          groupIds={groupIds}
          site={site}
          state="scheduled"
        />,
      );
    }
  }

  return (
    <div>
      <NightPlanSummary
        timestats={timeEntry.timestats}
        nightState={timeEntry.plan.nightStats}
        nightTitle={timeEntry.event.description}
        nightConditions={timeEntry.plan.nightConditions}
      />
      <AltAzPlot
        data={parseToVisitForPlot(timeEntry.plan.visits)}
        event={timeEntry.event}
        eveTwilight={eveTwilight}
        mornTwilight={mornTwilight}
        nightStart={nightStart}
        nightEnd={nightEnd}
        moonAltitude={moonAltitude}
        moonIllumination={moonIllumination}
        moonWaxing={moonWaxing}
        site={site}
        closureWindows={timeEntry.timelossWindows}
        hoverStore={hoverStore}
        height={plotHeight}
      />
      <Collapsible open={tablesOpen ?? true} onOpenChange={onTablesOpenChange}>
        {tablesOpen !== undefined && (
          <CollapsibleTrigger
            className={cn(
              "flex flex-row items-center gap-2 px-2 py-1 text-sm font-bold",
              "rounded-md dark:hover:bg-white/20 hover:bg-black/20",
            )}
          >
            {tablesOpen ? <FaChevronDown /> : <FaChevronRight />}
            {tablesOpen ? "Hide observations" : "Show observations"}
            {` (${timeEntry.plan.visits.length})`}
          </CollapsibleTrigger>
        )}
        <CollapsibleContent>
          <Table>
            <TableHeader>
              <TableRow
                className={cn(
                  "dark:bg-white/20 bg-black/20",
                  "*:h-6 *:font-bold",
                )}
              >
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead className="text-center" colSpan={2}>
                  Visibility
                </TableHead>
                <TableHead className="text-center" colSpan={2}>
                  Atom
                </TableHead>
                <TableHead className="text-center" colSpan={2}>
                  Step
                </TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
                <TableHead></TableHead>
              </TableRow>
              <TableRow
                className={cn(
                  "dark:bg-white/20 bg-black/20",
                  "*:h-6 *:font-bold",
                )}
              >
                <TableHead></TableHead>
                <TableHead>Observation Id</TableHead>
                <TableHead>Targets</TableHead>
                <TableHead>Observation Class</TableHead>
                <TableHead>Group</TableHead>
                <TableHead>Band</TableHead>
                <TableHead>Start Time</TableHead>
                <TableHead>Allowed Window</TableHead>
                <TableHead>Time Left</TableHead>
                <TableHead>Start</TableHead>
                <TableHead>End</TableHead>
                <TableHead>Start</TableHead>
                <TableHead>End</TableHead>
                <TableHead>Instrument</TableHead>
                <TableHead>FPU</TableHead>
                <TableHead>Grating</TableHead>
                <TableHead>Filters</TableHead>
                <TableHead>Cloud Cover</TableHead>
                <TableHead>Image Quality</TableHead>
                <TableHead>Water Vapor</TableHead>
                <TableHead>Sky Background</TableHead>
                <TableHead>Obs Completion</TableHead>
                <TableHead>Peak Score</TableHead>
                <TableHead>Score</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>{visitRows}</TableBody>
          </Table>
          <Table>
            <TableHeader>
              <TableRow
                className={cn(
                  "dark:bg-white/20 bg-black/20",
                  "*:h-6 *:font-bold",
                )}
              >
                <TableHead>Program Id</TableHead>
                <TableHead>Completition</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {Object.keys(timeEntry.plan.nightStats.programCompletion).length >
              0 ? (
                Object.keys(timeEntry.plan.nightStats.programCompletion).map(
                  (progId: string) => (
                    <TableRow
                      key={progId}
                      className={cn(
                        "odd:bg-muted/50 *:p-0 *:px-2",
                        "dark:hover:bg-white/30 hover:bg-black/30",
                      )}
                    >
                      <TableCell>{progId}</TableCell>
                      <TableCell>
                        {timeEntry.plan.nightStats.programCompletion[progId]}
                      </TableCell>
                    </TableRow>
                  ),
                )
              ) : (
                <TableRow
                  className={cn(
                    "odd:bg-muted/50 *:p-0 *:px-2",
                    "dark:hover:bg-white/30 hover:bg-black/30",
                  )}
                >
                  <TableCell>No available options</TableCell>
                  <TableCell></TableCell>
                </TableRow>
              )}
            </TableBody>
          </Table>
        </CollapsibleContent>
      </Collapsible>
    </div>
  );
}
