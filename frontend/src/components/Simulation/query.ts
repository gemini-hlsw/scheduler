import { graphql } from "@/gql";

// What a simulation run starting at $startTime would do with each weather
// change of the CSVs: start a night with it, plan its site again during a
// night, or ignore it. Read from the server's files or from the CSVs given.
export const simulationWeatherChangesQuery = graphql(`
  query simulationWeatherChanges(
    $startTime: String!
    $numNights: Int!
    $useServerFiles: Boolean!
    $gnCsv: String
    $gsCsv: String
    $alignToRun: Boolean!
  ) {
    simulationWeatherChanges(
      startTime: $startTime
      numNights: $numNights
      useServerFiles: $useServerFiles
      gnCsv: $gnCsv
      gsCsv: $gsCsv
      alignToRun: $alignToRun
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
