"""Entry point: start the WebSocket server and dispatch each task to harness.solve."""

import harness
import taskbridge

taskbridge.run(harness.solve)
