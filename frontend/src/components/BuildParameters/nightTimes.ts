import { SiteNightTimesEntry } from "@/gql/graphql";
import { SITE_TIME_ZONES, tzDateToString } from "@/helpers/utcTime";

/** Custom night start and end per site, as picked in the site's wall clock. */
export interface NightTimesPicked {
  GN: { start?: Date; end?: Date };
  GS: { start?: Date; end?: Date };
}

/**
 * The `nightTimes` of a build parameters input: one entry per site with a
 * custom start or end, or undefined when none has one.
 */
export function nightTimesInput(
  picked: NightTimesPicked,
): SiteNightTimesEntry[] | undefined {
  const entries: SiteNightTimesEntry[] = [];
  for (const site of ["GN", "GS"] as const) {
    const { start, end } = picked[site];
    if (!start && !end) continue;
    const timeZone = SITE_TIME_ZONES[site];
    entries.push({
      site,
      nightTimes: {
        nightStart: start ? tzDateToString(start, timeZone) : undefined,
        nightEnd: end ? tzDateToString(end, timeZone) : undefined,
      },
    } as SiteNightTimesEntry);
  }
  return entries.length ? entries : undefined;
}
