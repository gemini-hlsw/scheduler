import { useContext, useMemo, useState } from "react";
import {
  ObservableSubscription,
  useApolloClient,
  useQuery,
} from "@apollo/client";
import { toast } from "sonner";
import { addDays } from "date-fns/addDays";
import { differenceInCalendarDays } from "date-fns/differenceInCalendarDays";
import { type DateRange } from "react-day-picker";
import { cn } from "@/lib/utils";
import { getDefaultDate } from "@/helpers/defaultDate";
import { toDateOnlyString, toUtcIsoString } from "@/helpers/utcTime";
import { GlobalStateContext } from "../GlobalState/GlobalState";
import { SIMULATION_BACKEND } from "../GlobalState/RealtimeBackend";
import { runScheduleSubscription } from "../Validation/query";
import { getProgramList } from "../BuildParameters/query";
import { RunButton } from "../ControlPanel/RunButton";
import { VisibilityRange } from "../ControlPanel/VisibilityRange";
import { NightsNumber } from "../ControlPanel/NightsNumber";
import { ProgramSelectorDialog } from "../ControlPanel/ProgramSelectorDialog";
import SummaryTable from "../SummaryTable/SummaryTable";
import Results from "../Results/Results";
import { RunSummary } from "../../types";
import {
  NO_WEATHER,
  type WeatherChangeRow,
  type WeatherSelection,
  WeatherChangesDialog,
  toWeatherChangeInputs,
  usedChanges,
} from "./WeatherChangesDialog";

const { clientName, tab } = SIMULATION_BACKEND;

// The run in flight. Kept outside the component so switching tabs does not
// abandon it (its plans land in the global state); a new run replaces it.
let currentRun: ObservableSubscription | null = null;

function showRunError(message: string) {
  toast.error(message, {
    closeButton: true,
    duration: Infinity,
    toasterId: tab,
  });
}

/**
 * Controls of a one-off simulation run: the operation pipeline (EngineRT on GPP
 * data, SIM services) planning nights from the visibility start for both
 * sites, each as "generate plan" does and from the observations the previous
 * nights left, but computed for this user alone, like a validation run, so it
 * does not touch the process's plan or anyone else's run.
 */
export function SimulationRunControls() {
  const { setSimRunPlans, setSimRunSummary, simRunLoading, setSimRunLoading } =
    useContext(GlobalStateContext);
  const client = useApolloClient();

  const defaultDate = getDefaultDate(false);
  const [date, setDate] = useState<DateRange | undefined>({
    from: defaultDate,
    to: addDays(defaultDate, 10),
  });
  // This run's own selection: unlike the build parameters' one, it is not
  // shared with other browsers.
  const [deselected, setDeselected] = useState<Set<string>>(new Set());
  const [nights, setNights] = useState(1);
  // The run's weather: read from CSVs and checked in the weather dialog.
  const [weather, setWeather] = useState<WeatherSelection>(NO_WEATHER);
  const [weatherRows, setWeatherRows] = useState<WeatherChangeRow[]>([]);
  // The server plans no more nights than the visibility range holds.
  const rangeNights =
    date?.from && date?.to ? differenceInCalendarDays(date.to, date.from) : 0;
  const nightsValid =
    Number.isInteger(nights) && nights >= 1 && nights <= rangeNights;

  const {
    data: programList,
    loading: programsLoading,
    refetch,
  } = useQuery(getProgramList, {
    variables: {
      nightDate: date?.from ? toDateOnlyString(date.from) : null,
    },
    fetchPolicy: "no-cache",
    context: { clientName },
  });

  const programs = useMemo(
    () =>
      (programList?.availablePrograms ?? []).map((p) => ({
        label: p.refLabel,
        id: p.id,
        checked: !deselected.has(p.id),
        disabled: false,
      })),
    [programList, deselected],
  );
  const selectedIds = programs.filter((p) => p.checked).map((p) => p.id);

  function setPrograms(ids: string[], selected: boolean) {
    setDeselected((prev) => {
      const next = new Set(prev);
      ids.forEach((id) => (selected ? next.delete(id) : next.add(id)));
      return next;
    });
  }

  function runPlan() {
    if (!date?.from || !date?.to) return;
    setSimRunLoading(true);
    // Its plans would now overwrite the new run's.
    currentRun?.unsubscribe();

    function finish() {
      setSimRunLoading(false);
      run.unsubscribe();
      if (currentRun === run) currentRun = null;
    }

    function clearPlans() {
      setSimRunPlans([]);
      setSimRunSummary({} as RunSummary);
    }

    clearPlans();
    // The run sends a plan as soon as each one is computed, night after night, each with the
    // nights before it, then every night's plans, and ends. A NightPlansError is a plan that
    // failed: the run goes on, as in operation, unless it is the last message.
    const run = client
      .subscribe({
        query: runScheduleSubscription,
        fetchPolicy: "no-cache",
        context: { clientName },
        variables: {
          startTime: toUtcIsoString(date.from),
          endTime: toUtcIsoString(date.to),
          // The simulation server only accepts SIMULATION runs.
          mode: "SIMULATION" as const,
          // Each night is planned for both sites, as in operation.
          sites: "ALL_SITES",
          numNightsToSchedule: nights,
          semesterVisibility: false,
          programs: selectedIds,
          // Null: every night starts with the current weather.
          weatherChanges: weather.source
            ? toWeatherChangeInputs(usedChanges(weatherRows, weather.excluded))
            : null,
        },
      })
      .subscribe({
        next: ({ data, errors }) => {
          const result = data?.runSchedule;
          if (result?.__typename === "NewNightPlans") {
            setSimRunPlans(result.nightPlans.nightTimeline);
            setSimRunSummary(result.plansSummary);
          } else if (result?.__typename === "NightPlansError") {
            showRunError(result.error);
          } else {
            showRunError(
              errors?.[0]?.message ??
                "Unknown type, probably due to a mismatch between server and UI versions",
            );
            finish();
          }
        },
        error: (error) => {
          showRunError(error.message);
          finish();
        },
        // Every night is simulated, or the run failed.
        complete: finish,
      });
    currentRun = run;
  }

  return (
    <div
      className={cn(
        "border rounded-md flex flex-col gap-2 p-3",
        "dark:bg-white/20 bg-black/10",
      )}
    >
      <h1 className="font-bold">Simulation Run</h1>
      <VisibilityRange date={date} setDate={setDate} vertical={true} />
      <NightsNumber vertical={true} nights={nights} setNights={setNights} />
      <ProgramSelectorDialog
        programs={programs}
        setProgram={(id, selected) => setPrograms([id], selected)}
        setPrograms={setPrograms}
        resetPrograms={() => setDeselected(new Set())}
        full={true}
        loading={programsLoading}
        onOpen={() => refetch()}
      />
      <WeatherChangesDialog
        startTime={date?.from ? toUtcIsoString(date.from) : null}
        nights={nights}
        clientName={clientName}
        selection={weather}
        setSelection={setWeather}
        onRows={setWeatherRows}
        full={true}
      />
      <RunButton
        loadingPlan={simRunLoading}
        run={runPlan}
        // An empty program list reads as "every program" on the server, so
        // never send one.
        isRunDisabled={
          !date?.from ||
          !date?.to ||
          !nightsValid ||
          programsLoading ||
          selectedIds.length === 0
        }
        title="Run Simulation"
        full={true}
      />
    </div>
  );
}

/** The plans of the last one-off simulation run. */
export function SimulationRunResults() {
  const { simRunPlans, simRunSummary } = useContext(GlobalStateContext);
  if (simRunPlans.length === 0) return null;
  return (
    <div className="flex flex-col gap-2">
      <h1 className="font-bold">Simulation Run Results</h1>
      <SummaryTable plansSummary={simRunSummary} />
      <Results plans={simRunPlans} />
    </div>
  );
}
