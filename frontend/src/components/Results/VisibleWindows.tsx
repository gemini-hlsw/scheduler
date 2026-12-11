import { format } from "date-fns";
import { tz } from "@date-fns/tz";
import { Visit } from "../../types";

/** The visit's allowed observing ranges for the night, in site local time. */
export function VisibleWindows({
  windows,
  timeZone,
}: {
  windows: Visit["visibleWindows"];
  timeZone: string;
}) {
  if (!windows) return <>—</>;
  if (windows.length === 0) return <>none</>;
  const hhmm = (value: string) =>
    format(new Date(value), "HH:mm", { in: tz(timeZone) });
  return (
    <>
      {windows.map((w) => (
        <div key={w.start} className="whitespace-nowrap">
          {hhmm(w.start)}–{hhmm(w.end)}
        </div>
      ))}
    </>
  );
}
