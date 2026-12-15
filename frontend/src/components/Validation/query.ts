import { graphql } from "@/gql";

// Starts a run and brings back its plans, or a NightPlansError, on the same
// subscription: the server answers the connection that asked, so no run id is
// needed to tell concurrent users apart. NightPlansFields lives in
// GlobalState/scheduleSubscription.tsx.
export const runScheduleSubscription = graphql(`
  subscription runSchedule(
    $startTime: String!
    $endTime: String!
    $sites: Sites!
    $mode: SchedulerModes!
    $numNightsToSchedule: Int!
    $semesterVisibility: Boolean!
    $thesisFactor: Float
    $power: Int
    $metPower: Float
    $whaPower: Float
    $airPower: Float
    $visPower: Float
    $ranker: RankerName
    $programs: [String!]!
    $weatherChanges: [SimWeatherChangeInput!]
  ) {
    runSchedule(
      newScheduleInput: {
        startTime: $startTime
        sites: $sites
        mode: $mode
        endTime: $endTime
        thesisFactor: $thesisFactor
        power: $power
        metPower: $metPower
        whaPower: $whaPower
        airPower: $airPower
        visPower: $visPower
        ranker: $ranker
        semesterVisibility: $semesterVisibility
        numNightsToSchedule: $numNightsToSchedule
        programs: $programs
        weatherChanges: $weatherChanges
      }
    ) {
      __typename
      ... on NewNightPlans {
        nightPlans {
          ...NightPlansFields
        }
        plansSummary {
          summary
          metricsPerBand
        }
      }
      ... on NightPlansError {
        error
      }
    }
  }
`);
