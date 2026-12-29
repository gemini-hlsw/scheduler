import { useMutation, useQuery, useSubscription } from "@apollo/client";
import {
  resetIgnoredObservations,
  setIgnoredObservations,
} from "./mutation";
import { ignoredObservationsSubscription } from "./subscription";
import { ignorableObservationsQuery } from "./query";

/**
 * The observations and programs the operation plans leave out, on one backend.
 *
 * Like the program selection, the list lives on the server and is shared by
 * every browser: changes go up as mutations and come back through the
 * subscription. It takes effect on the next plan.
 *
 * @param clientName The Apollo client of the backend the panel talks to.
 */
export function useIgnoredObservations(clientName: string) {
  // Only what the operation Scheduler loaded in its last build, so it is
  // empty until the first build.
  const {
    data: observationsData,
    loading: observationsLoading,
    refetch,
  } = useQuery(ignorableObservationsQuery, {
    fetchPolicy: "no-cache",
    context: { clientName },
  });

  const { data: ignoredData, loading: ignoredLoading } = useSubscription(
    ignoredObservationsSubscription,
    { context: { clientName, queryDeduplication: false } },
  );
  const [setIgnored] = useMutation(setIgnoredObservations, {
    fetchPolicy: "no-cache",
    context: { clientName },
  });
  const [resetIgnored] = useMutation(resetIgnoredObservations, {
    fetchPolicy: "no-cache",
    context: { clientName },
  });

  return {
    observations: observationsData?.ignorableObservations ?? [],
    ignored: ignoredData?.ignoredObservationsUpdates.ignored ?? [],
    loading: observationsLoading || ignoredLoading,
    setIgnored: (ids: string[], ignored: boolean) =>
      setIgnored({ variables: { ids, ignored } }),
    reset: () => resetIgnored(),
    refetch: () => refetch(),
  };
}
