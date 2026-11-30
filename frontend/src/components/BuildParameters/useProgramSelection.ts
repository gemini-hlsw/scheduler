import { useMemo } from "react";
import { useMutation, useQuery, useSubscription } from "@apollo/client";
import { toDateOnlyString } from "@/helpers/utcTime";
import { resetProgramSelection, setProgramSelection } from "./mutation";
import { programSelectionSubscription } from "./subscription";
import { getProgramList } from "./query";

/**
 * The programs of a night and which of them are selected, on one backend.
 *
 * The selection lives on the server and is shared by every browser: each
 * change goes up as a mutation and comes back to all of them through the
 * subscription, which also sends the current selection when it connects.
 *
 * @param clientName The Apollo client of the backend the panel talks to.
 * @param nightDate The night being built: the list must match it, not today.
 */
export function useProgramSelection(
  clientName: string,
  nightDate: Date | undefined,
) {
  const {
    data: programList,
    loading: programListLoading,
    refetch: refetchProgramList,
  } = useQuery(getProgramList, {
    variables: { nightDate: nightDate ? toDateOnlyString(nightDate) : null },
    fetchPolicy: "no-cache",
    context: { clientName },
  });

  const { data: selectionData, loading: selectionLoading } = useSubscription(
    programSelectionSubscription,
    { context: { clientName, queryDeduplication: false } },
  );
  const [setSelection] = useMutation(setProgramSelection, {
    fetchPolicy: "no-cache",
    context: { clientName },
  });
  const [resetSelection] = useMutation(resetProgramSelection, {
    fetchPolicy: "no-cache",
    context: { clientName },
  });

  const programs = useMemo(() => {
    // The server keeps the unchecked programs, so ones it has not seen yet
    // (new night, new in the ODB) start checked.
    const deselected = new Set(
      selectionData?.programSelectionUpdates.deselected ?? [],
    );
    return (programList?.availablePrograms ?? []).map((p) => ({
      label: p.refLabel,
      id: p.id,
      checked: !deselected.has(p.id),
      disabled: false,
    }));
  }, [programList, selectionData]);

  const setPrograms = (programIds: string[], selected: boolean) =>
    setSelection({ variables: { programIds, selected } });

  return {
    programs,
    selectedIds: programs.filter((p) => p.checked).map((p) => p.id),
    // Until the shared selection arrives every program reads as checked.
    loading: programListLoading || selectionLoading,
    setPrograms,
    setProgram: (programId: string, selected: boolean) =>
      setPrograms([programId], selected),
    resetPrograms: () => resetSelection(),
    refetch: () => refetchProgramList(),
  };
}
