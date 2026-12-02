import {
  RealtimeBackendContext,
  SIMULATION_BACKEND,
} from "../GlobalState/RealtimeBackend";
import WeatherConditions from "../WeatherConditions/WeatherConditions";
import { DisplayWeather } from "../WeatherConditions/DisplayWeather";
import { cn } from "@/lib/utils";
import { SimulationRunControls, SimulationRunResults } from "./SimulationRun";

// Simulation runs on the simulation dyno: each one is a one-off plan computed
// by the operation pipeline for this user alone. The operation plan and its
// build parameters belong to the Operation tab.
export function Simulation() {
  return (
    <RealtimeBackendContext.Provider value={SIMULATION_BACKEND}>
      <div className="flex flex-col gap-2">
        <div className="flex flex-row md:flex-row w-full gap-2">
          <div className={cn("grow flex gap-2 flex-row")}>
            <SimulationRunControls />
            <WeatherConditions vertical={true} updateButton={true} />
            <DisplayWeather />
          </div>
        </div>
        <SimulationRunResults />
      </div>
    </RealtimeBackendContext.Provider>
  );
}
