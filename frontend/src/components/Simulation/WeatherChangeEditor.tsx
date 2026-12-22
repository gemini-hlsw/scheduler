import { useState } from "react";
import { Check, X } from "lucide-react";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { TableCell, TableRow } from "@/components/ui/table";
import type { SimWeatherChangeInput, Site } from "@/gql/graphql";
import { condition, localTime } from "./weatherFormat";

// The usual percentiles of each condition; Any is 1.
const IQ_VALUES = [0.2, 0.7, 0.85, 1];
const CC_VALUES = [0.5, 0.7, 0.8, 1];
const WV_VALUES = [0.2, 0.5, 0.8, 1];

const selectClass = cn(
  "h-9 rounded-md border border-input bg-transparent px-2 text-sm shadow-xs",
  "dark:bg-input/30 outline-none focus-visible:border-ring",
  "focus-visible:ring-ring/50 focus-visible:ring-[3px]",
);

/** A time as a datetime-local input shows it, read as UTC. */
const toInputTime = (time: string) => new Date(time).toISOString().slice(0, 16);

/** A datetime-local input's value, read as UTC; null if it is not a time. */
function fromInputTime(value: string): string | null {
  const time = new Date(`${value}:00Z`);
  return Number.isNaN(time.getTime())
    ? null
    : time.toISOString().replace(".000Z", "Z");
}

function ConditionSelect({
  prefix,
  values,
  value,
  onChange,
}: {
  prefix: string;
  values: number[];
  value: number;
  onChange: (value: number) => void;
}) {
  // A value read from a file need not be one of the usual ones.
  const options = values.includes(value)
    ? values
    : [...values, value].sort((a, b) => a - b);
  return (
    <select
      aria-label={prefix}
      className={selectClass}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
    >
      {options.map((v) => (
        <option key={v} value={v}>
          {condition(prefix, v)}
        </option>
      ))}
    </select>
  );
}

/**
 * A row of the weather table being added or changed: the site, the UTC time
 * and the conditions from then on. What the run does with it is known once it
 * is saved. onSave answers an error, or null once the change is saved. Enter
 * saves; Escape, handled by the dialog, cancels.
 */
export function WeatherChangeEditor({
  initial,
  onSave,
  onCancel,
}: {
  initial: SimWeatherChangeInput;
  onSave: (change: SimWeatherChangeInput) => string | null;
  onCancel: () => void;
}) {
  const [site, setSite] = useState<Site>(initial.site);
  const [time, setTime] = useState(toInputTime(initial.time));
  const [iq, setIq] = useState(initial.iq);
  const [cc, setCc] = useState(initial.cc);
  const [wv, setWv] = useState(initial.wv ?? 1);
  const [windSpeed, setWindSpeed] = useState(String(initial.windSpeed ?? 0));
  const [windDirection, setWindDirection] = useState(
    String(initial.windDirection ?? 0),
  );
  const [error, setError] = useState<string | null>(null);

  const utc = fromInputTime(time);
  const speed = Number(windSpeed);
  const direction = Number(windDirection);
  const speedValid = windSpeed !== "" && Number.isFinite(speed) && speed >= 0;
  const directionValid =
    windDirection !== "" &&
    Number.isFinite(direction) &&
    direction >= 0 &&
    direction < 360;
  const valid = utc !== null && speedValid && directionValid;

  function save() {
    if (utc === null || !valid) return;
    setError(
      onSave({
        site,
        time: utc,
        iq,
        cc,
        wv,
        windSpeed: speed,
        windDirection: direction,
      }),
    );
  }

  return (
    <TableRow
      className="bg-muted/50"
      onKeyDown={(e) => {
        // Enter in a field saves; on a button it presses the button.
        if (e.key === "Enter" && !(e.target instanceof HTMLButtonElement)) {
          save();
        }
      }}
    >
      <TableCell />
      <TableCell>
        <select
          aria-label="Site"
          className={selectClass}
          value={site}
          onChange={(e) => setSite(e.target.value as Site)}
        >
          <option value="GN">GN</option>
          <option value="GS">GS</option>
        </select>
      </TableCell>
      <TableCell className="text-muted-foreground">
        {utc ? localTime(utc, site) : "-"}
      </TableCell>
      <TableCell>
        <Input
          aria-label="UTC time"
          type="datetime-local"
          className="w-48"
          value={time}
          onChange={(e) => setTime(e.target.value)}
          aria-invalid={utc === null}
        />
      </TableCell>
      <TableCell>-</TableCell>
      <TableCell>
        <Badge variant="outline">Editing</Badge>
      </TableCell>
      <TableCell>
        <ConditionSelect
          prefix="IQ"
          values={IQ_VALUES}
          value={iq}
          onChange={setIq}
        />
      </TableCell>
      <TableCell>
        <ConditionSelect
          prefix="CC"
          values={CC_VALUES}
          value={cc}
          onChange={setCc}
        />
      </TableCell>
      <TableCell>
        <ConditionSelect
          prefix="WV"
          values={WV_VALUES}
          value={wv}
          onChange={setWv}
        />
      </TableCell>
      <TableCell>
        <div className="flex items-center gap-1">
          <Input
            aria-label="Wind speed (m/s)"
            type="number"
            min={0}
            step={0.1}
            className="w-20"
            value={windSpeed}
            onChange={(e) => setWindSpeed(e.target.value)}
            aria-invalid={!speedValid}
          />
          <span className="text-nowrap">m/s,</span>
          <Input
            aria-label="Wind direction (degrees)"
            type="number"
            min={0}
            max={359}
            step={1}
            className="w-20"
            value={windDirection}
            onChange={(e) => setWindDirection(e.target.value)}
            aria-invalid={!directionValid}
          />
          <span>°</span>
        </div>
      </TableCell>
      <TableCell className="text-red-500 whitespace-normal">{error}</TableCell>
      <TableCell>
        <div className="flex gap-1">
          <Button
            size="icon"
            variant="ghost"
            title="Save"
            aria-label="Save"
            disabled={!valid}
            onClick={save}
          >
            <Check />
          </Button>
          <Button
            size="icon"
            variant="ghost"
            title="Cancel"
            aria-label="Cancel"
            onClick={onCancel}
          >
            <X />
          </Button>
        </div>
      </TableCell>
    </TableRow>
  );
}
