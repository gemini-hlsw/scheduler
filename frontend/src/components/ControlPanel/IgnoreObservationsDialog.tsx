import { useMemo, useState } from "react";
import { FaEyeSlash, FaTimes } from "react-icons/fa";
import { ImSpinner9 } from "react-icons/im";
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";

// Enough to find one entry without rendering thousands of observations.
const MAX_RESULTS = 50;

interface SearchEntry {
  id: string;
  kind: "Program" | "Observation";
  detail: string;
}

/**
 * Search for an observation or a program to leave out of the operation plans.
 * Without a search it lists only what is ignored now.
 */
export function IgnoreObservationsDialog({
  observations,
  programLabels,
  ignored,
  setIgnored,
  reset,
  loading = false,
  onOpen,
}: {
  observations: { id: string; programId: string; title: string }[];
  programLabels: string[];
  ignored: string[];
  setIgnored: (ids: string[], ignored: boolean) => void;
  reset: () => void;
  loading?: boolean;
  onOpen?: () => void;
}) {
  const [search, setSearch] = useState("");

  // Programs from the night's list and from the last build, so a program can be
  // ignored before the operation Scheduler has loaded it.
  const entries = useMemo<SearchEntry[]>(() => {
    const programs = new Set(programLabels);
    observations.forEach((o) => programs.add(o.programId));
    const programEntries: SearchEntry[] = [...programs]
      .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }))
      .map((id) => ({ id, kind: "Program", detail: "All its observations" }));
    const observationEntries: SearchEntry[] = [...observations]
      .sort((a, b) => a.id.localeCompare(b.id, undefined, { numeric: true }))
      .map((o) => ({ id: o.id, kind: "Observation", detail: o.title }));
    return [...programEntries, ...observationEntries];
  }, [observations, programLabels]);

  const ignoredSet = new Set(ignored);
  const term = search.trim().toLowerCase();
  const matches = term
    ? entries
        .filter(
          (e) =>
            !ignoredSet.has(e.id) &&
            (e.id.toLowerCase().includes(term) ||
              e.detail.toLowerCase().includes(term)),
        )
        .slice(0, MAX_RESULTS)
    : [];
  const kindOf = new Map(entries.map((e) => [e.id, e.kind]));

  return (
    <Dialog onOpenChange={(open) => open && onOpen?.()}>
      <DialogTrigger asChild>
        <Button
          disabled={loading}
          variant="default"
          className={cn(
            "w-full",
            "dark:bg-blue-800 bg-blue-400",
            "dark:text-white text-black",
            "dark:hover:bg-blue-700 hover:bg-blue-500",
          )}
        >
          {loading ? <ImSpinner9 className="animate-spin" /> : <FaEyeSlash />}
          Ignore Observations{ignored.length > 0 && ` (${ignored.length})`}
        </Button>
      </DialogTrigger>
      <DialogContent className="sm:max-w-2xl max-h-5/6 flex flex-col">
        <DialogTitle className="text-center">Ignore Observations</DialogTitle>
        <p className="text-sm opacity-80">
          Ignored observations and programs are left out of the next operation
          plan.
        </p>
        <Input
          type="text"
          placeholder="Search an observation or program"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
        {term && (
          <div className="flex flex-col gap-1 overflow-y-auto max-h-64 border rounded-md p-2">
            {matches.length === 0 && (
              <span className="text-sm opacity-70">No matches.</span>
            )}
            {matches.map((e) => (
              <div
                key={`${e.kind}-${e.id}`}
                className="flex flex-row items-center gap-2"
              >
                <span className="text-xs opacity-70 w-24 shrink-0">
                  {e.kind}
                </span>
                <span className="font-mono text-sm">{e.id}</span>
                <span className="text-sm opacity-70 truncate grow">
                  {e.detail}
                </span>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => setIgnored([e.id], true)}
                >
                  Ignore
                </Button>
              </div>
            ))}
          </div>
        )}
        <div className="flex flex-row items-center justify-between">
          <h2 className="font-bold">Ignored ({ignored.length})</h2>
          <Button
            size="sm"
            variant="outline"
            disabled={ignored.length === 0}
            onClick={reset}
          >
            Clear All
          </Button>
        </div>
        <div className="flex flex-col gap-1 overflow-y-auto max-h-64">
          {ignored.length === 0 && (
            <span className="text-sm opacity-70">Nothing is ignored.</span>
          )}
          {ignored.map((id) => (
            <div key={id} className="flex flex-row items-center gap-2">
              <span className="text-xs opacity-70 w-24 shrink-0">
                {kindOf.get(id) ?? ""}
              </span>
              <span className="font-mono text-sm grow">{id}</span>
              <Button
                size="sm"
                variant="ghost"
                aria-label={`Stop ignoring ${id}`}
                onClick={() => setIgnored([id], false)}
              >
                <FaTimes />
              </Button>
            </div>
          ))}
        </div>
      </DialogContent>
    </Dialog>
  );
}
