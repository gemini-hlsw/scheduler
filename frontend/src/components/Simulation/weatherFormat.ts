import { SITE_TIME_ZONES } from "@/helpers/utcTime";

// 0.7 -> IQ70, 1.0 -> IQAny
export const condition = (prefix: string, value: number) =>
  value >= 1 ? `${prefix}Any` : `${prefix}${Math.round(value * 100)}`;

/** The time at the site, as "yyyy-mm-dd hh:mm". */
export function localTime(time: string, site: string) {
  return new Intl.DateTimeFormat("en-CA", {
    timeZone: SITE_TIME_ZONES[site] ?? "UTC",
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

/** The time in UTC, as "yyyy-mm-dd hh:mm". */
export const utcTime = (time: string) =>
  new Date(time).toISOString().slice(0, 16).replace("T", " ");
