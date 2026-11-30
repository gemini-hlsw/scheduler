import { useQuery, useSubscription } from "@apollo/client";
import { buildParametersQuery } from "./query";
import { buildParametersSubscription } from "./subscription";
import { stringDateToLocalString } from "@/helpers/utcTime";
import { cn } from "@/lib/utils";

/** "Default" stands for a parameter the backend was not given. */
export interface LastBuildParameters {
  visibilityStart: string;
  visibilityEnd: string;
  visibilityNights: number | null;
  gnStart: string;
  gnEnd: string;
  gsStart: string;
  gsEnd: string;
  simulatedNow: string;
}

/**
 * The build parameters a backend holds: read once, then kept up to date by the
 * subscription, which every browser's changes come back through.
 *
 * @param clientName The Apollo client of the backend the panel talks to.
 */
export function useLastBuildParameters(
  clientName: string,
): LastBuildParameters {
  const { data: queryData } = useQuery(buildParametersQuery, {
    fetchPolicy: "no-cache",
    context: { clientName },
  });
  const { data: subscriptionData } = useSubscription(
    buildParametersSubscription,
    { context: { clientName, queryDeduplication: false } },
  );

  const params = subscriptionData
    ? subscriptionData.buildParametersUpdates
    : queryData?.buildParameters;
  const nightTime = (site: string, key: "start" | "end") =>
    params?.nightTimes?.find((x) => x.site === site)?.[key];
  const localTime = (time: string | null | undefined, site: string) =>
    time ? stringDateToLocalString(time + "Z", site) : "Default";

  return {
    visibilityStart: params?.visibilityStart ?? "Default",
    visibilityEnd: params?.visibilityEnd ?? "Default",
    visibilityNights: params?.visibilityNights ?? null,
    gnStart: localTime(nightTime("Gemini North", "start"), "GN"),
    gnEnd: localTime(nightTime("Gemini North", "end"), "GN"),
    gsStart: localTime(nightTime("Gemini South", "start"), "GS"),
    gsEnd: localTime(nightTime("Gemini South", "end"), "GS"),
    // Shown as submitted, in UT. The backend advances it with the real clock,
    // so this is where the simulated night started, not where it is now.
    simulatedNow: params?.simulatedNow ?? "Default",
  };
}

export function TimeBadge({
  time,
  dateOnly = false,
}: {
  time: string;
  dateOnly?: boolean;
}) {
  if (time === "Default") {
    return (
      <span
        className={cn(
          "text-red-700 dark:text-red-200",
          "py-1 px-2 rounded-full text-sm font-mono",
        )}
      >
        Default
      </span>
    );
  }

  return (
    <span
      className={cn(
        "text-blue-700 dark:text-blue-100",
        "py-1 px-2 rounded-full text-sm font-mono",
      )}
    >
      {dateOnly
        ? time.substring(0, 10)
        : time.replace("T", " ").substring(0, 16)}
    </span>
  );
}

/** The operation visibility period: the default runs to the semester end. */
export function NightsBadge({ nights }: { nights: number | null }) {
  if (nights === null) {
    return <TimeBadge time="Default" />;
  }
  return (
    <span
      className={cn(
        "text-blue-700 dark:text-blue-100",
        "py-1 px-2 rounded-full text-sm font-mono",
      )}
    >
      {nights} {nights === 1 ? "night" : "nights"}
    </span>
  );
}

/** One row of the "Last Updated" column, the height of the input beside it. */
export function BadgeRow({ children }: { children: React.ReactNode }) {
  return (
    <div className="h-9 text-nowrap flex flex-row gap-1 items-center">
      {children}
    </div>
  );
}
