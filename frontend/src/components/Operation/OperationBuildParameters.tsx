import { useContext, useEffect, useMemo, useState } from "react";
import { useMutation } from "@apollo/client";
import { toast } from "sonner";
import { FaCog, FaTrash } from "react-icons/fa";
import { cn } from "@/lib/utils";
import { SITE_TIME_ZONES, toSiteWallClock } from "@/helpers/utcTime";
import { RunButton } from "../ControlPanel/RunButton";
import { ProgramSelectorDialog } from "../ControlPanel/ProgramSelectorDialog";
import { IgnoreObservationsDialog } from "../ControlPanel/IgnoreObservationsDialog";
import { VisibilityNights } from "../ControlPanel/VisibilityNights";
import { NightTimeInput, NightWindow } from "../ControlPanel/NightTimeInput";
import { GlobalStateContext } from "../GlobalState/GlobalState";
import { OPERATION_BACKEND } from "../GlobalState/RealtimeBackend";
import { updateBuildParameters } from "../BuildParameters/mutation";
import { useProgramSelection } from "../BuildParameters/useProgramSelection";
import { useIgnoredObservations } from "../BuildParameters/useIgnoredObservations";
import { nightTimesInput } from "../BuildParameters/nightTimes";
import {
  BadgeRow,
  NightsBadge,
  TimeBadge,
  useLastBuildParameters,
} from "../BuildParameters/lastBuildParameters";

const { clientName, tab } = OPERATION_BACKEND;

type Site = "GN" | "GS";

/**
 * Build parameters of the operation server. Operations always plan tonight:
 * they pick how many nights from tonight the visibility covers, and night
 * start and end as times inside tonight's default night (see operationNight).
 */
export default function OperationBuildParameters() {
  const [buildParams] = useMutation(updateBuildParameters, {
    fetchPolicy: "no-cache",
    context: { clientName },
  });
  const last = useLastBuildParameters(clientName);

  const [startTimeGN, setStartTimeGN] = useState<Date | undefined>(undefined);
  const [startTimeGS, setStartTimeGS] = useState<Date | undefined>(undefined);
  const [endTimeGN, setEndTimeGN] = useState<Date | undefined>(undefined);
  const [endTimeGS, setEndTimeGS] = useState<Date | undefined>(undefined);
  // Undefined runs the visibility to the end of the semester.
  const [visibilityNights, setVisibilityNights] = useState<number | undefined>(
    undefined,
  );

  // The times the backend accepts for a custom night: strictly between the
  // twilights, which it rounds up to the minute.
  const { operationNight } = useContext(GlobalStateContext);
  const nightWindows = useMemo(() => {
    const minute = 60 * 1000;
    const ceilMinute = (iso: string) =>
      Math.ceil(new Date(iso).getTime() / minute) * minute;
    const windows: Record<string, NightWindow> = {};
    for (const { site, start, end } of operationNight) {
      const timeZone = SITE_TIME_ZONES[site];
      windows[site] = {
        from: toSiteWallClock(new Date(ceilMinute(start) + minute), timeZone),
        to: toSiteWallClock(new Date(ceilMinute(end) - minute), timeZone),
      };
    }
    return windows;
  }, [operationNight]);

  // Once the night rolls over, times picked for the previous one no longer fit.
  useEffect(() => {
    const fits = (site: Site, d: Date | undefined) =>
      !d ||
      (nightWindows[site] !== undefined &&
        nightWindows[site].from <= d &&
        d <= nightWindows[site].to);
    if (!fits("GN", startTimeGN)) setStartTimeGN(undefined);
    if (!fits("GN", endTimeGN)) setEndTimeGN(undefined);
    if (!fits("GS", startTimeGS)) setStartTimeGS(undefined);
    if (!fits("GS", endTimeGS)) setEndTimeGS(undefined);
  }, [nightWindows]);

  function setNightStartToNow(site: Site, setTime: (d: Date) => void) {
    const now = toSiteWallClock(new Date(), SITE_TIME_ZONES[site]);
    now.setSeconds(0, 0);
    const window = nightWindows[site];
    if (window && window.from <= now && now <= window.to) {
      setTime(now);
    } else {
      toast.error(`${site} night has not started yet, or is already over.`, {
        toasterId: tab,
      });
    }
  }

  // The list must match the night being built, not today: the earliest
  // custom night start, if any.
  const nightDate = [startTimeGN, startTimeGS]
    .filter((d): d is Date => Boolean(d))
    .sort((a, b) => a.getTime() - b.getTime())[0];
  const selection = useProgramSelection(clientName, nightDate);
  const ignoredObservations = useIgnoredObservations(clientName);

  function sendBuildParams() {
    buildParams({
      variables: {
        buildParamsInput: {
          nightTimes: nightTimesInput({
            GN: { start: startTimeGN, end: endTimeGN },
            GS: { start: startTimeGS, end: endTimeGS },
          }),
          programList: selection.selectedIds,
          visibilityNights,
        },
      },
    });
  }

  const nightTimeInputs: {
    site: Site;
    title: string;
    time: Date | undefined;
    setTime: (d: Date | undefined) => void;
    isStart: boolean;
  }[] = [
    {
      site: "GN",
      title: "GN HST Night Start",
      time: startTimeGN,
      setTime: setStartTimeGN,
      isStart: true,
    },
    {
      site: "GN",
      title: "GN HST Night End",
      time: endTimeGN,
      setTime: setEndTimeGN,
      isStart: false,
    },
    {
      site: "GS",
      title: "GS CLT Night Start",
      time: startTimeGS,
      setTime: setStartTimeGS,
      isStart: true,
    },
    {
      site: "GS",
      title: "GS CLT Night End",
      time: endTimeGS,
      setTime: setEndTimeGS,
      isStart: false,
    },
  ];

  return (
    <div
      className={cn(
        "border rounded-md flex flex-col gap-2 p-3 flex-wrap",
        "dark:bg-white/20 bg-black/10",
      )}
    >
      <div className="flex flex-row gap-2">
        <div className="flex gap-1 items-center flex-col">
          <h1 className="font-bold self-start">Build Parameters</h1>
          <VisibilityNights
            nights={visibilityNights}
            setNights={setVisibilityNights}
            vertical={true}
          />
          {nightTimeInputs.map(({ site, title, time, setTime, isStart }) => (
            <NightTimeInput
              key={title}
              title={title}
              dateTime={time}
              setDateTime={setTime}
              window={nightWindows[site]}
              setToNow={
                isStart ? () => setNightStartToNow(site, setTime) : undefined
              }
              vertical={true}
              clearButton={
                <FaTrash
                  className={cn(time ? "text-red-500 cursor-pointer" : "")}
                  onClick={() => setTime(undefined)}
                />
              }
            />
          ))}
        </div>
        <div className="flex flex-col gap-1">
          <h1 className="font-bold text-nowrap px-2">Last Updated</h1>
          <BadgeRow>
            <NightsBadge nights={last.visibilityNights} />
          </BadgeRow>
          <BadgeRow>
            <TimeBadge time={last.gnStart} />
          </BadgeRow>
          <BadgeRow>
            <TimeBadge time={last.gnEnd} />
          </BadgeRow>
          <BadgeRow>
            <TimeBadge time={last.gsStart} />
          </BadgeRow>
          <BadgeRow>
            <TimeBadge time={last.gsEnd} />
          </BadgeRow>
        </div>
      </div>
      <div className="grid grid-cols-2 gap-2">
        <ProgramSelectorDialog
          programs={selection.programs}
          setProgram={selection.setProgram}
          setPrograms={selection.setPrograms}
          resetPrograms={selection.resetPrograms}
          validationMode={false}
          full={true}
          loading={selection.loading}
          // Programs can leave the ODB while the night stays the same, and the
          // query only reruns when nightDate changes: read the latest on open.
          onOpen={selection.refetch}
        />
        <RunButton
          loadingPlan={false}
          run={sendBuildParams}
          // An empty programList reads as "no filter" and the build loads every
          // program of the current day, so never send one.
          isRunDisabled={
            selection.loading || selection.selectedIds.length === 0
          }
          title="Send Parameters"
          icon={<FaCog />}
          full={true}
        />
      </div>
      <IgnoreObservationsDialog
        observations={ignoredObservations.observations}
        programLabels={selection.programs.map((p) => p.label)}
        ignored={ignoredObservations.ignored}
        setIgnored={ignoredObservations.setIgnored}
        reset={ignoredObservations.reset}
        loading={ignoredObservations.loading}
        // The loaded observations change with every build: read the latest on open.
        onOpen={ignoredObservations.refetch}
      />
    </div>
  );
}
