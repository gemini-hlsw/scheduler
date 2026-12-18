import { useState } from "react";
import { useQuery } from "@apollo/client";
import { FaCloudSun } from "react-icons/fa";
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

export type WeatherChangeRow =
  SimulationWeatherChangesQuery["simulationWeatherChanges"][number];

// Where the weather changes are read: the server's simulation files, or CSVs
// the user picked. Kept as text, so the preview follows the run's dates.
export type WeatherSource =
  | { kind: "server" }
  | { kind: "upload"; gnCsv?: string; gsCsv?: string };

export interface WeatherSelection {
  source: WeatherSource | null;
  alignToRun: boolean;
  // Rows left out by the user, by rowKey.
  excluded: Set<string>;
}

export const NO_WEATHER: WeatherSelection = {
  source: null,
  alignToRun: false,
  excluded: new Set(),
};

const SITE_TIMEZONE: Record<string, string> = {
  GN: "Pacific/Honolulu",
  GS: "America/Santiago",
};

export const rowKey = (row: WeatherChangeRow) => `${row.site}|${row.time}`;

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

// 0.7 -> IQ70, 1.0 -> IQAny
const condition = (prefix: string, value: number) =>
  value >= 1 ? `${prefix}Any` : `${prefix}${Math.round(value * 100)}`;

function localTime(time: string, site: string) {
  return new Intl.DateTimeFormat("en-CA", {
    timeZone: SITE_TIMEZONE[site] ?? "UTC",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  })
    .format(new Date(time))
    .replace(",", "");
}

const utcTime = (time: string) =>
  new Date(time).toISOString().slice(0, 16).replace("T", " ");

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
 * Loads the weather changes of a simulation run from weather CSVs (the
 * server's simulation files, or the user's), shows what the run will do with
 * each one, and lets the user leave some out. A change at a night's start sets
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

  const { data, loading, error } = useQuery(simulationWeatherChangesQuery, {
    skip: !source || !startTime || nights < 1,
    variables: {
      startTime: startTime ?? "",
      numNights: nights,
      useServerFiles: source?.kind === "server",
      gnCsv: source?.kind === "upload" ? (source.gnCsv ?? null) : null,
      gsCsv: source?.kind === "upload" ? (source.gsCsv ?? null) : null,
      alignToRun,
    },
    fetchPolicy: "no-cache",
    context: { clientName },
    onCompleted: (result) => onRows(result.simulationWeatherChanges),
    onError: () => onRows([]),
  });
  const rows = effectiveRows(
    source ? (data?.simulationWeatherChanges ?? []) : [],
    excluded,
  );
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
      })
      .catch((e) => setReadError(`${site} file could not be read: ${e}`));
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
      <DialogContent className="sm:max-w-11/12 max-h-5/6 overflow-y-auto">
        <DialogTitle className="text-center">Simulation Weather</DialogTitle>
        <DialogDescription>
          Each change at or before a night&apos;s start sets the conditions the
          night starts with (the latest wins). Each change during a night is a
          weather change event: its site is planned again from then on. The
          first night starts with the current weather if no change sets it;
          later nights keep the weather the last change left.
        </DialogDescription>

        <div className="flex flex-row flex-wrap items-end gap-3">
          <Button
            className={buttonClass}
            onClick={() =>
              update({ source: { kind: "server" }, excluded: new Set() })
            }
          >
            Load server weather files
          </Button>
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
            }}
          >
            Use the current weather
          </Button>
        </div>

        {!startTime && <p>Choose the visibility range first.</p>}
        {readError && <p className="text-red-500">{readError}</p>}
        {error && <p className="text-red-500">{error.message}</p>}
        {source && !loading && !error && rows.length === 0 && (
          <p>No weather changes in the files.</p>
        )}

        {rows.length > 0 && (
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
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map((row) => {
                // A replaced change can still be ticked: it starts the night
                // if the changes after it are left out.
                const usable = canBeUsed(row);
                const included = usable && !excluded.has(rowKey(row));
                const used = included && row.kind !== "IGNORED";
                return (
                  <TableRow
                    key={rowKey(row)}
                    className={cn(!used && "opacity-50")}
                  >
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
