import { useState } from "react";
import { useQuery } from "@apollo/client";
import { FaCloudSun } from "react-icons/fa";
import { Pencil, Plus, Trash2 } from "lucide-react";
import { ImSpinner9 } from "react-icons/im";
import { cn } from "@/lib/utils";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type {
  SimWeatherChangeInput,
  SimulationWeatherChangesQuery,
} from "@/gql/graphql";
import { simulationWeatherChangesQuery } from "./query";
import { WeatherChangeEditor } from "./WeatherChangeEditor";
import { condition, localTime, utcTime } from "./weatherFormat";

export type WeatherChangeRow =
  SimulationWeatherChangesQuery["simulationWeatherChanges"][number];

// Where the weather changes come from, always the user: CSVs they picked, kept
// as text so the preview follows the run's dates; or the table as they edited
// it, the changes themselves. The server's own weather files are not used.
export type WeatherSource =
  | { kind: "upload"; gnCsv?: string; gsCsv?: string }
  | { kind: "edited"; changes: SimWeatherChangeInput[] };

export interface WeatherSelection {
  source: WeatherSource | null;
  alignToRun: boolean;
  // Rows left out by the user, by rowKey.
  excluded: Set<string>;
}

// The editing state of a row being added.
const NEW_ROW = "new";

export const NO_WEATHER: WeatherSelection = {
  source: null,
  alignToRun: false,
  excluded: new Set(),
};

// A change is its site and time: the server and the editor write times apart.
export const rowKey = (row: { site: string; time: string }) =>
  `${row.site}|${Date.parse(row.time)}`;

/**
 * A change before a night: the one that starts it, or one a later change
 * before the same night replaced. Both carry the night; a change outside the
 * run's nights has none, and can never be used.
 */
const isBeforeNight = (row: WeatherChangeRow) =>
  row.nightIndex != null &&
  (row.kind === "START_OF_NIGHT" || row.kind === "IGNORED");

/** Whether a row can be used at all: not outside the run's nights. */
export const canBeUsed = (row: WeatherChangeRow) =>
  row.kind !== "IGNORED" || isBeforeNight(row);

/**
 * The rows with what the run does with each, once the rows the user left out
 * are taken away. The preview classifies the rows as if all were used: of the
 * changes before a night, the latest starts it and the others are replaced.
 * Leaving that one out makes the latest one before it start the night
 * instead, as the server does with the changes it is sent. A row left out
 * keeps what the preview says.
 */
export function effectiveRows(
  rows: WeatherChangeRow[],
  excluded: Set<string>,
): WeatherChangeRow[] {
  const nightKey = (row: WeatherChangeRow) => `${row.site}|${row.nightIndex}`;
  const starts = new Map<string, WeatherChangeRow>();
  for (const row of rows) {
    if (!isBeforeNight(row) || excluded.has(rowKey(row))) continue;
    const current = starts.get(nightKey(row));
    // The server takes them in time order, a later one replacing an earlier one.
    if (!current || Date.parse(row.time) >= Date.parse(current.time)) {
      starts.set(nightKey(row), row);
    }
  }
  return rows.map((row) => {
    if (!isBeforeNight(row) || excluded.has(rowKey(row))) return row;
    return starts.get(nightKey(row)) === row
      ? { ...row, kind: "START_OF_NIGHT", note: "The night starts with it." }
      : {
          ...row,
          kind: "IGNORED",
          note: "Replaced by a later change before the night.",
        };
  });
}

/** The rows the run will use: included by the user and not ignored. */
export function usedChanges(
  rows: WeatherChangeRow[],
  excluded: Set<string>,
): WeatherChangeRow[] {
  return effectiveRows(rows, excluded).filter(
    (r) => r.kind !== "IGNORED" && !excluded.has(rowKey(r)),
  );
}

/** The weather changes as runSchedule takes them. */
export function toWeatherChangeInputs(
  rows: WeatherChangeRow[],
): SimWeatherChangeInput[] {
  return rows.map((r) => ({
    site: r.site,
    time: r.time,
    iq: r.iq,
    cc: r.cc,
    wv: r.wv,
    windDirection: r.windDirection,
    windSpeed: r.windSpeed,
  }));
}

const KIND_LABEL: Record<string, string> = {
  START_OF_NIGHT: "Starts the night",
  NEW_PLAN: "New plan",
  IGNORED: "Ignored",
};

function KindBadge({ kind }: { kind: string }) {
  return (
    <Badge
      variant={
        kind === "NEW_PLAN"
          ? "default"
          : kind === "START_OF_NIGHT"
            ? "secondary"
            : "outline"
      }
    >
      {KIND_LABEL[kind] ?? kind}
    </Badge>
  );
}

/**
 * Loads the weather changes of a simulation run from the user's weather CSVs,
 * or from none, shows what the run will do with
 * each one, and lets the user leave some out, add some or change them. The
 * first edit turns the table into the changes themselves: the files are no
 * longer read, nor aligned to the run. A change at a night's start sets
 * the conditions the night starts with; each one during a night is a weather
 * change event and a new plan for its site. Nights with none use the current
 * weather.
 */
export function WeatherChangesDialog({
  startTime,
  nights,
  clientName,
  selection,
  setSelection,
  onRows,
  full = false,
}: {
  // The run's start, as runSchedule takes it; null while no range is chosen.
  startTime: string | null;
  nights: number;
  clientName: string;
  selection: WeatherSelection;
  setSelection: (selection: WeatherSelection) => void;
  // The preview rows, for the run to send.
  onRows: (rows: WeatherChangeRow[]) => void;
  full?: boolean;
}) {
  const { source, alignToRun, excluded } = selection;
  const [readError, setReadError] = useState<string | null>(null);
  // The row being changed, by rowKey, or NEW_ROW for one being added.
  const [editing, setEditing] = useState<string | null>(null);
  const edited = source?.kind === "edited" ? source.changes : null;

  const { data, previousData, loading, error } = useQuery(
    simulationWeatherChangesQuery,
    {
      skip: !source || !startTime || nights < 1 || edited?.length === 0,
      variables: {
        startTime: startTime ?? "",
        numNights: nights,
        gnCsv: source?.kind === "upload" ? (source.gnCsv ?? null) : null,
        gsCsv: source?.kind === "upload" ? (source.gsCsv ?? null) : null,
        alignToRun,
        changes: edited,
      },
      fetchPolicy: "no-cache",
      context: { clientName },
      onCompleted: (result) => onRows(result.simulationWeatherChanges),
      onError: () => onRows([]),
    },
  );
  // While an edit is classified, the table keeps the rows before it.
  const result = data ?? (edited ? previousData : undefined);
  const serverRows =
    !source || edited?.length === 0
      ? []
      : (result?.simulationWeatherChanges ?? []);
  const rows = effectiveRows(serverRows, excluded);
  const used = usedChanges(rows, excluded);
  const starts = used.filter((r) => r.kind === "START_OF_NIGHT").length;
  const newPlans = used.length - starts;

  function update(changes: Partial<WeatherSelection>) {
    setSelection({ ...selection, ...changes });
  }

  function readCsv(site: "GN" | "GS", file?: File) {
    if (!file) return;
    setReadError(null);
    file
      .text()
      .then((text) => {
        const previous = source?.kind === "upload" ? source : {};
        update({
          source: {
            kind: "upload",
            ...previous,
            [site === "GN" ? "gnCsv" : "gsCsv"]: text,
          },
          excluded: new Set(),
        });
        setEditing(null);
      })
      .catch((e) => setReadError(`${site} file could not be read: ${e}`));
  }

  // The changes as the table holds them: the files' ones until the first edit.
  const currentChanges = edited ?? toWeatherChangeInputs(serverRows);

  function setChanges(changes: SimWeatherChangeInput[], next: Set<string>) {
    update({ source: { kind: "edited", changes }, excluded: next });
    // No query is run for none.
    if (changes.length === 0) onRows([]);
  }

  /** Adds a change, or puts it in place of the one at `replacing`. */
  function saveChange(
    change: SimWeatherChangeInput,
    replacing: string | null,
  ): string | null {
    const others = currentChanges.filter((c) => rowKey(c) !== replacing);
    if (others.some((c) => rowKey(c) === rowKey(change))) {
      return `There is already a ${change.site} change at that time.`;
    }
    const next = new Set(excluded);
    // A changed row left out stays left out.
    if (replacing && next.delete(replacing)) next.add(rowKey(change));
    setChanges([...others, change], next);
    setEditing(null);
    return null;
  }

  function removeChange(key: string) {
    const next = new Set(excluded);
    next.delete(key);
    setChanges(
      currentChanges.filter((c) => rowKey(c) !== key),
      next,
    );
    if (editing === key) setEditing(null);
  }

  // A new change copies the last one's site and conditions (or is GN, IQ70
  // CC50), at the run's start.
  function newChange(): SimWeatherChangeInput {
    const time = startTime
      ? new Date(`${startTime.replace(" ", "T")}Z`).toISOString()
      : new Date().toISOString();
    const last = currentChanges.at(-1);
    return last
      ? { ...last, time }
      : {
          site: "GN",
          time,
          iq: 0.7,
          cc: 0.5,
          wv: 1,
          windSpeed: 0,
          windDirection: 0,
        };
  }

  function toggle(row: WeatherChangeRow, include: boolean) {
    const next = new Set(excluded);
    if (include) next.delete(rowKey(row));
    else next.add(rowKey(row));
    update({ excluded: next });
  }

  const buttonClass = cn(
    "dark:bg-blue-800 bg-blue-400",
    "dark:text-white text-black",
    "dark:hover:bg-blue-700 hover:bg-blue-500",
  );

  return (
    <Dialog>
      <DialogTrigger asChild>
        <Button
          variant="default"
          className={cn(buttonClass, full ? "w-full" : "")}
        >
          {loading ? <ImSpinner9 className="animate-spin" /> : <FaCloudSun />}
          {source
            ? `Weather: ${starts} night start${starts === 1 ? "" : "s"}, ${newPlans} new plan${newPlans === 1 ? "" : "s"}`
            : "Weather: current"}
        </Button>
      </DialogTrigger>
      <DialogContent
        className="sm:max-w-11/12 max-h-5/6 overflow-y-auto"
        // The row editor's menus are portaled out of the dialog: a click in
        // one is not a click outside it.
        onInteractOutside={(e) => {
          const target = e.target as Element | null;
          if (target?.closest("[data-slot=combobox-content]")) {
            e.preventDefault();
          }
        }}
        onEscapeKeyDown={(e) => {
          // Escape while a row is edited ends the editing, not the dialog;
          // with one of its menus open, it only closes the menu.
          if (editing === null) return;
          e.preventDefault();
          if (!document.querySelector("[data-slot=combobox-content]")) {
            setEditing(null);
          }
        }}
      >
        <DialogTitle className="text-center">Simulation Weather</DialogTitle>
        <DialogDescription>
          Each change at or before a night&apos;s start sets the conditions the
          night starts with (the latest wins). Each change during a night is a
          weather change event: its site is planned again from then on. The
          first night starts with the current weather if no change sets it;
          later nights keep the weather the last change left.
        </DialogDescription>

        <div className="flex flex-row flex-wrap items-end gap-3">
          {(["GN", "GS"] as const).map((site) => (
            <div key={site} className="flex flex-col gap-1">
              <Label htmlFor={`weather-csv-${site}`}>
                {site} weather CSV
                {source?.kind === "upload" &&
                  (site === "GN" ? source.gnCsv : source.gsCsv) &&
                  " (loaded)"}
              </Label>
              <Input
                id={`weather-csv-${site}`}
                type="file"
                accept=".csv,text/csv"
                className="w-64"
                onChange={(e) => readCsv(site, e.target.files?.[0])}
              />
            </div>
          ))}
          <div className="flex items-center gap-2">
            <Checkbox
              id="weather-align"
              checked={alignToRun}
              // An edited table holds the changes as aligned when edited.
              disabled={edited !== null}
              onCheckedChange={(checked) =>
                update({ alignToRun: checked === true, excluded: new Set() })
              }
            />
            <Label htmlFor="weather-align">
              Move the files&apos; first night to the run&apos;s first night
            </Label>
          </div>
          <Button
            variant="outline"
            disabled={!source}
            onClick={() => {
              setSelection(NO_WEATHER);
              onRows([]);
              setEditing(null);
            }}
          >
            Use the current weather
          </Button>
        </div>

        {!startTime && <p>Choose the visibility range first.</p>}
        {readError && <p className="text-red-500">{readError}</p>}
        {error && <p className="text-red-500">{error.message}</p>}
        {source && !loading && !error && rows.length === 0 && !editing && (
          <p>
            {edited
              ? "No weather changes: add one."
              : "No weather changes in the files."}
          </p>
        )}

        <div className="flex flex-row flex-wrap items-center gap-3">
          <Button
            variant="outline"
            // Until the files' changes are read, there is nothing to add to.
            disabled={!startTime || (loading && !edited) || editing !== null}
            onClick={() => setEditing(NEW_ROW)}
          >
            <Plus />
            Add a change
          </Button>
          {edited && (
            <span className="text-sm text-muted-foreground">
              Edited table: the files are no longer read. Loading them again
              discards the edits.
            </span>
          )}
        </div>

        {(rows.length > 0 || editing === NEW_ROW) && (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Use</TableHead>
                <TableHead>Site</TableHead>
                <TableHead>Local time</TableHead>
                <TableHead>UTC</TableHead>
                <TableHead>Night</TableHead>
                <TableHead>Effect</TableHead>
                <TableHead>IQ</TableHead>
                <TableHead>CC</TableHead>
                <TableHead>WV</TableHead>
                <TableHead>Wind</TableHead>
                <TableHead>Note</TableHead>
                <TableHead />
              </TableRow>
            </TableHeader>
            <TableBody>
              {editing === NEW_ROW && (
                <WeatherChangeEditor
                  initial={newChange()}
                  onSave={(change) => saveChange(change, null)}
                  onCancel={() => setEditing(null)}
                />
              )}
              {rows.map((row) => {
                const key = rowKey(row);
                if (editing === key) {
                  return (
                    <WeatherChangeEditor
                      key={key}
                      initial={toWeatherChangeInputs([row])[0]}
                      onSave={(change) => saveChange(change, key)}
                      onCancel={() => setEditing(null)}
                    />
                  );
                }
                // A replaced change can still be ticked: it starts the night
                // if the changes after it are left out.
                const usable = canBeUsed(row);
                const included = usable && !excluded.has(key);
                const used = included && row.kind !== "IGNORED";
                return (
                  <TableRow key={key} className={cn(!used && "opacity-50")}>
                    <TableCell>
                      <Checkbox
                        checked={included}
                        disabled={!usable}
                        onCheckedChange={(checked) =>
                          toggle(row, checked === true)
                        }
                      />
                    </TableCell>
                    <TableCell>{row.site}</TableCell>
                    <TableCell>{localTime(row.time, row.site)}</TableCell>
                    <TableCell>{utcTime(row.time)}</TableCell>
                    <TableCell>
                      {row.nightIndex != null ? row.nightIndex + 1 : "-"}
                    </TableCell>
                    <TableCell>
                      <KindBadge kind={row.kind} />
                    </TableCell>
                    <TableCell>{condition("IQ", row.iq)}</TableCell>
                    <TableCell>{condition("CC", row.cc)}</TableCell>
                    <TableCell>{condition("WV", row.wv)}</TableCell>
                    <TableCell>
                      {row.windSpeed} m/s, {row.windDirection}°
                    </TableCell>
                    <TableCell>{row.note}</TableCell>
                    <TableCell>
                      <div className="flex gap-1">
                        <Button
                          size="icon"
                          variant="ghost"
                          title="Change"
                          aria-label="Change"
                          disabled={editing !== null || loading}
                          onClick={() => setEditing(key)}
                        >
                          <Pencil />
                        </Button>
                        <Button
                          size="icon"
                          variant="ghost"
                          title="Delete"
                          aria-label="Delete"
                          disabled={editing !== null || loading}
                          onClick={() => removeChange(key)}
                        >
                          <Trash2 />
                        </Button>
                      </div>
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        )}
      </DialogContent>
    </Dialog>
  );
}
