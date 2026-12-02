# Copyright (c) 2016-2025 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

import asyncio
from typing import Dict, Optional

from scheduler.config import config
from scheduler.core.builder import modes
from scheduler.services.logger_factory import create_logger
from scheduler.orchestration.scheduler_process import SchedulerProcess
from scheduler.engine import SchedulerParameters
from scheduler.engine.params import default_operation_parameters
from scheduler.services.ephemeris import EphemerisLookup

_logger = create_logger(__name__, with_id=False)

__all__ = ["ProcessManager", "process_manager"]


class ProcessManager:
    """
    Manages multiple scheduler processes, allowing for their creation, monitoring, and termination.
    It will keep track of all active scheduler processes and ensure they run as expected.
    Every scheduler process will be identified by a unique process ID provided by the UI subscription
    if running in validation or simulation mode, if running in operation mode it will be "operation".
    """

    def __init__(self):
        """
        Initialize the ProcessManager and the processes' dictionary.
        """
        # Initialize the process manager
        # If operation_mode initialize single scheduler process
        self.active_processes: Dict[str, SchedulerProcess] = {}
        self.operation_process_id: Optional[str] = None
        self._lock = asyncio.Lock()

    async def add_scheduler_process(self, process_id: str, request_params: Optional[SchedulerParameters]):
        """
        Add a new scheduler process to the manager.

        Args:
                process_id (str): A unique identifier for the scheduler process.
                request_params (SchedulerParameters): The parameters for the scheduler process.
        """
        self.active_processes[process_id] = SchedulerProcess(process_id, request_params)
        await self.active_processes[process_id].start_task()

    async def stop_process(self, process_id: str):
        """
        Stop a scheduler process and remove it from the manager.

        Args:
                process_id (str): The unique identifier of the scheduler process to stop.
        """
        if process_id in self.active_processes:
            await self.active_processes[process_id].stop_process()
            del self.active_processes[process_id]

    async def set_operation_process(self, process_id: str):
        # Add the process without parameters as those should be setup separately
        from lucupy.minimodel import ALL_SITES

        # The server's mode decides how the process behaves (see RealtimeProfile).
        params = default_operation_parameters(mode=modes.app_mode)

        if config.app.external_ephemerides:
            for site in ALL_SITES:
                await EphemerisLookup().load_from_s3(site, params.start, params.end)

        await self.add_scheduler_process(process_id, params)
        self.operation_process_id = process_id
        _logger.info(f"Set operation process ID: {process_id}")

    def get_operation_id(self) -> Optional[str]:
        """The id of the operation scheduler process, or None outside operation mode."""
        return self.operation_process_id

    def get_operation_process(self) -> Optional[SchedulerProcess]:
        """The real-time SchedulerProcess the UI drives (operation or simulation).

        In OPERATION and SIMULATION mode the process must exist, so a missing one
        raises RuntimeError. In VALIDATION mode None is a normal answer.
        """
        process = (
            self.active_processes.get(self.operation_process_id) if self.operation_process_id is not None else None
        )
        if process is None and modes.app_mode in modes.REALTIME_MODES:
            raise RuntimeError(
                "Operation process is not available: the scheduler "
                f"is in {modes.app_mode.name} mode but no operation process is running."
            )
        return process

    async def clear_operation_process(self):
        await self.stop_process(self.operation_process_id)
        self.operation_process_id = None

    async def start(self):
        """
        Start the process manager and monitor all scheduler processes.

        In operation and simulation mode, start a single real-time scheduler process with the
        current time as start. Both use the id "operation", which the UI subscribes to.
        Otherwise, listen for new scheduler process requests from the scheduler_process_queue.
        """
        if modes.app_mode in modes.REALTIME_MODES:
            await self.set_operation_process("operation")
        else:
            # Start new_process_queue check
            pass
        _logger.info("Process manager started.")
        # Monitor all scheduler processes
        # while True:
        #    for process_id, process in self.active_processes.items():
        #        if not process.is_running:
        #            # Let the UI know that the process has stopped
        #            _logger.warning(f"Scheduler process {process_id} has stopped unexpectedly.")
        #    await asyncio.sleep(60)  # Check every minute

    async def stop(self):
        for process in list(self.active_processes.values()):
            await process.stop_process()
        self.active_processes.clear()
        self.operation_process_id = None
        _logger.info("Process manager stopped.")


process_manager = ProcessManager()
