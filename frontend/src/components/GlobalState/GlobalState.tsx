import React, { createContext, useState, ReactNode } from "react";

// ------------------------------------------------------------
// Populate initial data, just for testing, should be removed
import { NightPlanType, RunSummary, SiteNight } from "../../types";
import { NightPlansWithEvent, RankerName } from "@/gql/graphql";
import { PlanReview, usePlanReview } from "./planReview";
// ------------------------------------------------------------

interface GlobalStateContextType {
  connectionState: { name: string; isConnected: boolean | null };
  setConnectionState: React.Dispatch<
    React.SetStateAction<{ name: string; isConnected: boolean | null }>
  >;
  // Each backend (validation, operation, simulation) keeps its own plans and
  // loading flag, so a push or error from one never lands on another's tab.
  nightPlans: NightPlanType[];
  setNightPlans: React.Dispatch<React.SetStateAction<NightPlanType[]>>;
  // The operation backend pushes plans on its own, so a new one waits for the
  // user to accept or discard it (see planReview.ts).
  rtPlanReview: PlanReview;
  // One-off simulation runs (runSchedule on the simulation server).
  simRunPlans: NightPlanType[];
  setSimRunPlans: React.Dispatch<React.SetStateAction<NightPlanType[]>>;
  simRunSummary: RunSummary;
  setSimRunSummary: React.Dispatch<React.SetStateAction<RunSummary>>;
  simRunLoading: boolean;
  setSimRunLoading: React.Dispatch<React.SetStateAction<boolean>>;
  operationNight: SiteNight[];
  setOperationNight: React.Dispatch<React.SetStateAction<SiteNight[]>>;
  rtPlan: NightPlansWithEvent;
  setRtPlan: React.Dispatch<React.SetStateAction<NightPlansWithEvent>>;
  plansSummary: RunSummary;
  setPlansSummary: React.Dispatch<React.SetStateAction<RunSummary>>;
  thesis: number;
  setThesis: React.Dispatch<React.SetStateAction<number>>;
  power: number;
  setPower: React.Dispatch<React.SetStateAction<number>>;
  metPower: number;
  setMetPower: React.Dispatch<React.SetStateAction<number>>;
  visPower: number;
  setVisPower: React.Dispatch<React.SetStateAction<number>>;
  whaPower: number;
  setWhaPower: React.Dispatch<React.SetStateAction<number>>;
  airPower: number;
  setAirPower: React.Dispatch<React.SetStateAction<number>>;
  ranker: RankerName;
  setRanker: React.Dispatch<React.SetStateAction<RankerName>>;
  semesterVisibility: boolean;
  setSemesterVisibility: React.Dispatch<React.SetStateAction<boolean>>;
  loadingPlan: boolean;
  setLoadingPlan: React.Dispatch<React.SetStateAction<boolean>>;
  rtLoadingPlan: boolean;
  setRtLoadingPlan: React.Dispatch<React.SetStateAction<boolean>>;
  fwhm: number;
  setFwhm: React.Dispatch<React.SetStateAction<number>>;
  airmass: number;
  setAirmass: React.Dispatch<React.SetStateAction<number>>;
  wavelength: number;
  setWavelength: React.Dispatch<React.SetStateAction<number>>;
  cloudCover: number;
  setCloudCover: React.Dispatch<React.SetStateAction<number>>;
  waterVapor: number;
  setWaterVapor: React.Dispatch<React.SetStateAction<number>>;
  windDirection: number;
  setWindDirection: React.Dispatch<React.SetStateAction<number>>;
  windSpeed: number;
  setWindSpeed: React.Dispatch<React.SetStateAction<number>>;
}

export const GlobalStateContext = createContext<GlobalStateContextType>(null!);

export default function GlobalStateProvider({
  children,
}: {
  children: ReactNode;
}) {
  const [connectionState, setConnectionState] = useState({
    name: "",
    isConnected: null,
  });
  const [nightPlans, setNightPlans] = useState<NightPlanType[]>([]);
  const rtPlanReview = usePlanReview();
  const [simRunPlans, setSimRunPlans] = useState<NightPlanType[]>([]);
  const [simRunSummary, setSimRunSummary] = useState<RunSummary>({
    summary: {},
    metricsPerBand: {},
  });
  const [simRunLoading, setSimRunLoading] = useState(false);
  const [operationNight, setOperationNight] = useState<SiteNight[]>([]);
  const [rtPlan, setRtPlan] = useState<NightPlansWithEvent>(
    {} as NightPlansWithEvent,
  );
  const [plansSummary, setPlansSummary] = useState<RunSummary>({
    summary: {},
    metricsPerBand: {},
  });
  const [thesis, setThesis] = useState(1.1);
  const [power, setPower] = useState(2);
  const [metPower, setMetPower] = useState(1.0);
  const [visPower, setVisPower] = useState(1.0);
  const [whaPower, setWhaPower] = useState(1.0);
  const [airPower, setAirPower] = useState(0.0);
  const [ranker, setRanker] = useState<RankerName>("DEFAULT");
  // Inputs to the image quality percentile: FWHM in arcsec, wavelength in micrometers
  const [fwhm, setFwhm] = useState(0.9);
  const [airmass, setAirmass] = useState(1.0);
  const [wavelength, setWavelength] = useState(0.55);
  const [cloudCover, setCloudCover] = useState(0.7);
  const [waterVapor, setWaterVapor] = useState(1.0);
  const [windDirection, setWindDirection] = useState(20);
  const [windSpeed, setWindSpeed] = useState(5);
  const [semesterVisibility, setSemesterVisibility] = useState(false);
  const [loadingPlan, setLoadingPlan] = useState(false);
  const [rtLoadingPlan, setRtLoadingPlan] = useState(false);

  return (
    <GlobalStateContext.Provider
      value={{
        connectionState,
        setConnectionState,
        nightPlans,
        setNightPlans,
        rtPlanReview,
        simRunPlans,
        setSimRunPlans,
        simRunSummary,
        setSimRunSummary,
        simRunLoading,
        setSimRunLoading,
        operationNight,
        setOperationNight,
        rtPlan,
        setRtPlan,
        plansSummary,
        setPlansSummary,
        thesis,
        setThesis,
        power,
        setPower,
        metPower,
        setMetPower,
        visPower,
        setVisPower,
        whaPower,
        setWhaPower,
        airPower,
        setAirPower,
        ranker,
        setRanker,
        semesterVisibility,
        setSemesterVisibility,
        loadingPlan,
        setLoadingPlan,
        rtLoadingPlan,
        setRtLoadingPlan,
        fwhm,
        setFwhm,
        airmass,
        setAirmass,
        wavelength,
        setWavelength,
        cloudCover,
        setCloudCover,
        waterVapor,
        setWaterVapor,
        windDirection,
        setWindDirection,
        windSpeed,
        setWindSpeed,
      }}
    >
      {children}
    </GlobalStateContext.Provider>
  );
}
