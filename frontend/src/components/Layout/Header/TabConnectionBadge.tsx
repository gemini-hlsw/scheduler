import { ReactiveVar, useReactiveVar } from "@apollo/client";
import { useLocation } from "react-router-dom";
import { isSchedulerConnectedVar } from "@/apollo-client";
import { ConnectionBadge } from "@/components/ui/connectionBadge";
import {
  OPERATION_BACKEND,
  SIMULATION_BACKEND,
} from "../../GlobalState/RealtimeBackend";

// The scheduler server each tab talks to, and the state of its subscription
// (websocket) connection. Tabs missing here use no single scheduler server, so
// they show no badge rather than another tab's.
const TAB_SERVERS: Record<
  string,
  { name: string; isConnectedVar: ReactiveVar<boolean> }
> = {
  "/validation": {
    name: "Validation",
    isConnectedVar: isSchedulerConnectedVar,
  },
  "/operation": OPERATION_BACKEND,
  "/simulation": SIMULATION_BACKEND,
};

export function TabConnectionBadge() {
  const { pathname } = useLocation();
  const server = TAB_SERVERS[pathname];
  return server ? <ServerBadge {...server} /> : null;
}

function ServerBadge({
  name,
  isConnectedVar,
}: {
  name: string;
  isConnectedVar: ReactiveVar<boolean>;
}) {
  const isConnected = useReactiveVar(isConnectedVar);
  return (
    <ConnectionBadge
      isOnline={isConnected}
      text={`${name} | `}
      className="font-bold"
    />
  );
}
