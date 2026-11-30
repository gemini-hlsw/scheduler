import { useState } from "react";
import { useMutation } from "@apollo/client";
import { DateRange } from "react-day-picker";
import { FaCog, FaTrash } from "react-icons/fa";
import { cn } from "@/lib/utils";
import { getSiteOffset, toUtcIsoString, utcToLocal } from "@/helpers/utcTime";
import { RunButton } from "../ControlPanel/RunButton";
import { ProgramSelectorDialog } from "../ControlPanel/ProgramSelectorDialog";
import { VisibilityRange } from "../ControlPanel/VisibilityRange";
import { DateTimeSelector } from "../ControlPanel/DateTimeSelector";
import { SIMULATION_BACKEND } from "../GlobalState/RealtimeBackend";
import { updateBuildParameters } from "../BuildParameters/mutation";
import { useProgramSelection } from "../BuildParameters/useProgramSelection";
import { nightTimesInput } from "../BuildParameters/nightTimes";
import {
  BadgeRow,
  TimeBadge,
  useLastBuildParameters,
} from "../BuildParameters/lastBuildParameters";

const { clientName } = SIMULATION_BACKEND;

// Simulated Now is no longer set from the UI. Its state and the value sent to the backend
// are kept, so set this back to true to bring the input (and its badge) back.
const SHOW_SIMULATED_NOW = false;

/** The site's current wall-clock time, to the second. */
function siteNow(site: "GN" | "GS"): Date {
  return new Date(
    new Date(utcToLocal(new Date(), getSiteOffset(site)))
      .toISOString()
      .split(".")[0]
      .replace("T", " "),
  );
}

/**
 * Build parameters of the simulation server. Off the real night, a simulation
 * picks any visibility range and any night start and end.
 */
export default function SimulationBuildParameters() {
  const [buildParams] = useMutation(updateBuildParameters, {
    fetchPolicy: "no-cache",
    context: { clientName },
  });
  const last = useLastBuildParameters(clientName);

  const [date, setDate] = useState<DateRange | undefined>({
    from: undefined,
    to: undefined,
  });
  const [startTimeGN, setStartTimeGN] = useState<Date | undefined>(undefined);
  const [startTimeGS, setStartTimeGS] = useState<Date | undefined>(undefined);
  const [endTimeGN, setEndTimeGN] = useState<Date | undefined>(undefined);
  const [endTimeGS, setEndTimeGS] = useState<Date | undefined>(undefined);
  // Optional. Left empty, the backend starts the simulated clock at the built
  // night's evening twilight; set it to jump straight into the night instead.
  const [simulatedNow, setSimulatedNow] = useState<Date | undefined>(undefined);

  // The list must match the night being built, not today. Same order the
  // backend uses: visibility start first, then the earliest night start.
  const nightDate =
    date?.from ??
    [startTimeGN, startTimeGS]
      .filter((d): d is Date => Boolean(d))
      .sort((a, b) => a.getTime() - b.getTime())[0];
  const selection = useProgramSelection(clientName, nightDate);

  function sendBuildParams() {
    buildParams({
      variables: {
        buildParamsInput: {
          nightTimes: nightTimesInput({
            GN: { start: startTimeGN, end: endTimeGN },
            GS: { start: startTimeGS, end: endTimeGS },
          }),
          programList: selection.selectedIds,
          visibilityEnd: date?.to ? toUtcIsoString(date.to) : undefined,
          visibilityStart: date?.from ? toUtcIsoString(date.from) : undefined,
          simulatedNow: simulatedNow ? toUtcIsoString(simulatedNow) : undefined,
        },
      },
    });
  }

  const nightTimeInputs: {
    title: string;
    time: Date | undefined;
    setTime: (d: Date | undefined) => void;
    setToNow?: () => void;
  }[] = [
    {
      title: "GN HST Night Start",
      time: startTimeGN,
      setTime: setStartTimeGN,
      setToNow: () => setStartTimeGN(siteNow("GN")),
    },
    { title: "GN HST Night End", time: endTimeGN, setTime: setEndTimeGN },
    {
      title: "GS CLT Night Start",
      time: startTimeGS,
      setTime: setStartTimeGS,
      setToNow: () => setStartTimeGS(siteNow("GS")),
    },
    { title: "GS CLT Night End", time: endTimeGS, setTime: setEndTimeGS },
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
          <VisibilityRange
            date={date}
            setDate={setDate}
            vertical={true}
            clearButton={
              <FaTrash
                className={cn(
                  date?.to || date?.from ? "text-red-500 cursor-pointer" : "",
                )}
                onClick={() => setDate({ from: undefined, to: undefined })}
              />
            }
          />
          {nightTimeInputs.map(({ title, time, setTime, setToNow }) => (
            <DateTimeSelector
              key={title}
              title={title}
              dateTime={time!}
              setDateTime={setTime}
              setToNow={setToNow ?? (() => {})}
              setToNowButton={setToNow !== undefined}
              vertical={true}
              clearButton={
                <FaTrash
                  className={cn(time ? "text-red-500 cursor-pointer" : "")}
                  onClick={() => setTime(undefined)}
                />
              }
            />
          ))}
          {SHOW_SIMULATED_NOW && (
            <DateTimeSelector
              title="Simulated Now (UT)"
              dateTime={simulatedNow!}
              setDateTime={setSimulatedNow}
              setToNow={() => {}}
              setToNowButton={false}
              vertical={true}
              clearButton={
                <FaTrash
                  className={cn(
                    simulatedNow ? "text-red-500 cursor-pointer" : "",
                  )}
                  onClick={() => setSimulatedNow(undefined)}
                />
              }
            />
          )}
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
        <div className="flex flex-col gap-1">
          <h1 className="font-bold text-nowrap px-2">Last Updated</h1>
          <BadgeRow>
            <TimeBadge time={last.visibilityStart} dateOnly={true} />
            -
            <TimeBadge time={last.visibilityEnd} dateOnly={true} />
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
          {SHOW_SIMULATED_NOW && (
            <BadgeRow>
              <TimeBadge time={last.simulatedNow} />
            </BadgeRow>
          )}
        </div>
      </div>
    </div>
  );
}
