import { graphql } from "@/gql";

// What a simulation run starting at $startTime would do with each weather
// change of the CSVs: start a night with it, plan its site again during a
// night, or ignore it. Read from the CSVs the user picked, or the changes
// themselves when given (an edited table): never from the server's own files.
export const simulationWeatherChangesQuery = graphql(`
  query simulationWeatherChanges(
    $startTime: String!
    $numNights: Int!
    $gnCsv: String
    $gsCsv: String
    $alignToRun: Boolean!
    $changes: [SimWeatherChangeInput!]
  ) {
    simulationWeatherChanges(
      startTime: $startTime
      numNights: $numNights
      gnCsv: $gnCsv
      gsCsv: $gsCsv
      alignToRun: $alignToRun
      changes: $changes
    ) {
      site
      time
      localNight
      iq
      cc
      wv
      windDirection
      windSpeed
      kind
      nightIndex
      note
    }
  }
`);
