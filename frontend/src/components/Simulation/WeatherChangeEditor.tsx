import { useState } from "react";
import { Check, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { TableCell, TableRow } from "@/components/ui/table";
import { DateTimePicker } from "@/components/ui/DateTimePicker";
import { OptionSelect } from "@/components/ui/OptionSelect";
import type { SimWeatherChangeInput, Site } from "@/gql/graphql";
import { condition, localTime } from "./weatherFormat";

// The usual percentiles of each condition; Any is 1.
const IQ_VALUES = [0.2, 0.7, 0.85, 1];
const CC_VALUES = [0.5, 0.7, 0.8, 1];
const WV_VALUES = [0.2, 0.5, 0.8, 1];

const SITE_OPTIONS: { label: string; value: Site }[] = [
  { label: "GN", value: "GN" },
  { label: "GS", value: "GS" },
];

// The time picker edits a Date's local (browser) fields: they hold the UTC
// time, whatever the browser's time zone.
const toUtcWallClock = (time: string) => {
  const d = new Date(time);
  return new Date(
    d.getUTCFullYear(),
    d.getUTCMonth(),
    d.getUTCDate(),
    d.getUTCHours(),
    d.getUTCMinutes(),
  );
};

const fromUtcWallClock = (d: Date) =>
  new Date(
    Date.UTC(
      d.getFullYear(),
      d.getMonth(),
      d.getDate(),
      d.getHours(),
      d.getMinutes(),
    ),
  )
    .toISOString()
    .replace(".000Z", "Z");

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
  const options = (
    values.includes(value) ? values : [...values, value].sort((a, b) => a - b)
  ).map((v) => ({ label: condition(prefix, v), value: v }));
  return (
    <OptionSelect
      aria-label={prefix}
      className="w-28"
      options={options}
      value={value}
      onChange={onChange}
      placeholder={prefix}
    />
  );
}

/**
 * A row of the weather table being added or changed: the site, the UTC time
 * and the conditions from then on. What the run does with it is known once it
 * is saved. onSave answers an error, or null once the change is saved. Enter
 * in a wind field saves; Escape, handled by the dialog, cancels.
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
  const [time, setTime] = useState(toUtcWallClock(initial.time));
  const [iq, setIq] = useState(initial.iq);
  const [cc, setCc] = useState(initial.cc);
  const [wv, setWv] = useState(initial.wv ?? 1);
  const [windSpeed, setWindSpeed] = useState(String(initial.windSpeed ?? 0));
  const [windDirection, setWindDirection] = useState(
    String(initial.windDirection ?? 0),
  );
  const [error, setError] = useState<string | null>(null);

  const utc = fromUtcWallClock(time);
  const speed = Number(windSpeed);
  const direction = Number(windDirection);
  const speedValid = windSpeed !== "" && Number.isFinite(speed) && speed >= 0;
  const directionValid =
    windDirection !== "" &&
    Number.isFinite(direction) &&
    direction >= 0 &&
    direction < 360;
  const valid = speedValid && directionValid;

  function save() {
    if (!valid) return;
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
        // Elsewhere Enter picks a menu item, sets the time or presses a button.
        const target = e.target as HTMLElement;
        if (e.key === "Enter" && target.getAttribute("type") === "number") {
          save();
        }
      }}
    >
      <TableCell />
      <TableCell>
        <OptionSelect
          aria-label="Site"
          className="w-24"
          options={SITE_OPTIONS}
          value={site}
          onChange={setSite}
          placeholder="Site"
        />
      </TableCell>
      <TableCell className="text-muted-foreground">
        {localTime(utc, site)}
      </TableCell>
      <TableCell>
        <DateTimePicker date={time} setDate={setTime} />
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
