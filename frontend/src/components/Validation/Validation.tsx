import { useContext, useEffect } from "react";
import { GlobalStateContext } from "../GlobalState/GlobalState";

// For testing
import SummaryTable from "../SummaryTable/SummaryTable";
import RankerTweaker from "../RankerTweaker/RankerTweaker";
import Results from "../Results/Results";
import {
  PROGRAM_LIST_VALIDATION,
  ProgramListType,
} from "../ControlPanel/ProgramSelection/ProgramList";
import {
  ObservableSubscription,
  useApolloClient,
  useReactiveVar,
} from "@apollo/client";
import { toast } from "sonner";
import { runScheduleSubscription } from "./query";
import { RunSummary } from "../../types";
import { toUtcIsoString } from "@/helpers/utcTime";
import ControlPanel from "../ControlPanel/ControlPanel";
import { type DateRange } from "react-day-picker";
import { isSchedulerConnectedVar } from "@/apollo-client";

// The run in flight. Kept outside the component so switching tabs does not
// abandon it (its plans land in the global state); a new run replaces it.
let currentRun: ObservableSubscription | null = null;

function showRunError(message: string) {
  toast.error(message, {
    closeButton: true,
    duration: Infinity,
    toasterId: "validation",
  });
}

export default function Validation() {
  const {
    setConnectionState,
    nightPlans,
    setNightPlans,
    plansSummary,
    setPlansSummary,
    thesis,
    power,
    metPower,
    whaPower,
    airPower,
    visPower,
    ranker,
    loadingPlan,
    setLoadingPlan,
  } = useContext(GlobalStateContext);
  const client = useApolloClient();

  const isValidationConnected = useReactiveVar(isSchedulerConnectedVar);

  useEffect(() => {
    setConnectionState({
      name: "Validation",
      isConnected: isValidationConnected,
    });
  }, [isValidationConnected]);

  function runPlan(
    date: DateRange,
    site: string,
    programs: ProgramListType[],
    numNight: number,
    semesterVisibility: boolean,
  ) {
    setLoadingPlan(true);
    // Its plans would now overwrite the new run's.
    currentRun?.unsubscribe();
    const variables = {
      startTime: toUtcIsoString(date.from),
      endTime: toUtcIsoString(date.to),
      mode: "VALIDATION" as const,
      sites: site,
      numNightsToSchedule: numNight,
      thesisFactor: thesis,
      semesterVisibility: semesterVisibility,
      power: power,
      whaPower: whaPower,
      airPower: airPower,
      metPower: metPower,
      visPower: visPower,
      // Only sent from here: the backend rejects a per-run ranker outside VALIDATION.
      ranker: ranker,
      programs: programs.filter((p) => p.checked).map((p) => p.id),
    };

    function finish() {
      setLoadingPlan(false);
      run.unsubscribe();
      if (currentRun === run) currentRun = null;
    }

    function clearPlans() {
      setNightPlans([]);
      setPlansSummary({} as RunSummary);
    }

    // The run sends exactly one result: its plans or a NightPlansError.
    const run = client
      .subscribe({
        query: runScheduleSubscription,
        fetchPolicy: "no-cache",
        variables,
      })
      .subscribe({
        next: ({ data, errors }) => {
          const result = data?.runSchedule;
          if (result?.__typename === "NewNightPlans") {
            setNightPlans(result.nightPlans.nightTimeline);
            setPlansSummary(result.plansSummary);
          } else if (result?.__typename === "NightPlansError") {
            showRunError(result.error);
            clearPlans();
          } else {
            showRunError(
              errors?.[0]?.message ??
                "Unknown type, probably due to a mismatch between server and UI versions",
            );
            clearPlans();
          }
          finish();
        },
        error: (error) => {
          showRunError(error.message);
          clearPlans();
          finish();
        },
        // Closed without a result: the server went away mid-run.
        complete: () => setLoadingPlan(false),
      });
    currentRun = run;
  }

  return (
    <div className="flex flex-col gap-2">
      <ControlPanel
        runPlan={runPlan}
        programList={PROGRAM_LIST_VALIDATION}
        loadingPlan={loadingPlan}
        validationMode={true}
      />
      <RankerTweaker />
      <SummaryTable plansSummary={plansSummary} />
      <Results plans={nightPlans} />
    </div>
  );
}
