"""Code-execution sandbox adapters: E2B, Daytona, Modal, Runloop (category 3).

One module for all four, deviating from one-file-per-provider on purpose: the
design doc preferred raw HTTP, but every provider in this market is SDK-first
and the underlying protocols (connect-RPC, gRPC) are not plain-httpx friendly
— so these adapters wrap the official SDKs, share the command wrapper and
result normalization below, and separate files named `e2b.py` / `modal.py`
would shadow the SDK packages they import. SDK imports are lazy (inside
methods), so importing the registry does not require every SDK to be present.

Semantics shared by all four:
- One task = one full lifecycle: create sandbox -> execute -> teardown. The
  runner's latency measurement covers all of it — the number an agent
  actually experiences when it reaches for a fresh sandbox.
- A non-zero exit code is DATA, not a provider failure: the sandbox did its
  job, the program failed, and the rubric checks will score what it printed.
  Adapters raise only when the provider itself fails (API error, create
  failure), which the runner records as an error row — reliability data.
- `units_consumed` is measured wall-clock seconds of sandbox lifetime,
  `unit` is "second": this market bills per compute-time, so a slow provider
  is also an expensive one, and §4.5's per-unit costing is what lets the
  cost axis see that.
- Teardown is best-effort and never fails a run; every create also sets the
  provider's own TTL/auto-stop so an unkilled sandbox self-destructs instead
  of billing forever.
"""

from __future__ import annotations

import base64
import contextlib
import time
from typing import Any

from agent_trust.harness.models import ProviderResponse, Task
from agent_trust.providers.base import ProviderAdapter


def python_command(code: str) -> str:
    """A shell-safe one-liner that runs arbitrary Python.

    Base64 sidesteps every quoting hazard: the alphabet contains no shell
    metacharacters, so the same command string works across every provider
    that executes through a shell. Modal is the exception — its exec takes an
    argv list, so it gets the code directly with no shell in between.
    """
    encoded = base64.b64encode(code.encode()).decode()
    return f'python3 -c "import base64;exec(base64.b64decode(\'{encoded}\').decode())"'


def _rows(stdout: str | None, stderr: str | None, exit_code: Any) -> list[dict]:
    """Normalize one execution to the category's declared result schema."""
    return [
        {
            "stdout": stdout or "",
            "stderr": stderr or "",
            "exit_code": int(exit_code) if exit_code is not None else -1,
        }
    ]


class E2BAdapter(ProviderAdapter):
    """E2B: Firecracker microVMs, the market's popularity default."""

    name = "e2b"
    cost_per_unit_usd = 0.00003  # 2 vCPU x $0.000014/s + 512 MiB x $0.0000045/GiB/s
    unit = "second"
    pricing_ref = "https://e2b.dev/pricing, 2026-08 — published per-resource rates summed for the default template (2 vCPU, 512 MiB)"

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "E2B_API_KEY")

    def config(self) -> dict:
        return {
            **super().config(),
            "endpoint": "e2b SDK (AsyncSandbox, default template)",
            "params": {"entry": "python3 -c, base64-wrapped", "template": "default"},
        }

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        from e2b import AsyncSandbox
        from e2b.sandbox.commands.command_handle import CommandExitException

        code = task.input["code"]
        request = {"sdk": "e2b", "entry": "python3 -c (base64-wrapped)", "code": code}
        t0 = time.perf_counter()
        # sandbox TTL a little past our own timeout: if teardown fails, the
        # provider's own reaper ends the billing
        sandbox = await AsyncSandbox.create(timeout=int(timeout_s) + 30)
        try:
            try:
                result = await sandbox.commands.run(python_command(code), timeout=timeout_s)
                stdout, stderr, exit_code = result.stdout, result.stderr, result.exit_code
            except CommandExitException as e:
                # non-zero exit: the program failed, the provider did not
                stdout, stderr, exit_code = e.stdout, e.stderr, e.exit_code
            sandbox_id = getattr(sandbox, "sandbox_id", None)
        finally:
            with contextlib.suppress(Exception):
                await sandbox.kill()
        return ProviderResponse(
            request=request,
            raw_response={
                "sandbox_id": sandbox_id,
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": exit_code,
            },
            results=_rows(stdout, stderr, exit_code),
            units_consumed=round(time.perf_counter() - t0, 3),
        )


class DaytonaAdapter(ProviderAdapter):
    """Daytona: container sandboxes, marketed on cold-start speed."""

    name = "daytona"
    cost_per_unit_usd = 0.000019  # ~1 vCPU + 1 GiB; vCPU rate at reported E2B parity
    unit = "second"
    pricing_ref = "https://www.daytona.io/pricing, 2026-08 — approximate: Linux rates not published on-page, derived from third-party price-parity reporting for the default sandbox (1 vCPU, 1 GiB); verify against dashboard billing (open item 10)"

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "DAYTONA_API_KEY")

    def config(self) -> dict:
        return {
            **super().config(),
            "endpoint": "daytona SDK (AsyncDaytona, default snapshot)",
            "params": {"entry": "python3 -c, base64-wrapped"},
        }

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        from daytona import AsyncDaytona

        code = task.input["code"]
        request = {"sdk": "daytona", "entry": "python3 -c (base64-wrapped)", "code": code}
        client = AsyncDaytona()
        sandbox = None
        t0 = time.perf_counter()
        try:
            sandbox = await client.create(timeout=timeout_s)
            response = await sandbox.process.exec(
                python_command(code), timeout=int(timeout_s)
            )
            # Daytona returns one combined output stream in `result`; the
            # schema's stderr is optional for exactly this kind of provider.
            stdout, exit_code = response.result, response.exit_code
            sandbox_id = getattr(sandbox, "id", None)
        finally:
            if sandbox is not None:
                with contextlib.suppress(Exception):
                    await client.delete(sandbox)
            with contextlib.suppress(Exception):
                await client.close()
        return ProviderResponse(
            request=request,
            raw_response={"sandbox_id": sandbox_id, "result": stdout, "exit_code": exit_code},
            results=_rows(stdout, None, exit_code),
            units_consumed=round(time.perf_counter() - t0, 3),
        )


class ModalAdapter(ProviderAdapter):
    """Modal: gVisor sandboxes inside a broader compute platform."""

    name = "modal"
    cost_per_unit_usd = 0.000046  # 1 core x $0.00003942/s + 1 GiB x $0.00000667/s (sandbox rates)
    unit = "second"
    pricing_ref = "https://modal.com/pricing, 2026-08 — published sandbox per-resource rates summed for 1 core + 1 GiB"

    # Sandboxes hang off an app; one long-lived named app keeps the
    # dashboard tidy and creation cheap.
    APP_NAME = "agent-trust-bench"

    def __init__(self) -> None:
        self.require_env(self.name, "MODAL_TOKEN_ID")
        self.require_env(self.name, "MODAL_TOKEN_SECRET")

    def config(self) -> dict:
        return {
            **super().config(),
            "endpoint": "modal SDK (Sandbox, default image)",
            "params": {"entry": "python3 -c argv, no shell", "app": self.APP_NAME},
        }

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        import modal

        code = task.input["code"]
        # argv straight through — Modal's exec takes a list, so no shell and
        # no wrapper; the code runs exactly as written
        request = {"sdk": "modal", "entry": "python3 -c argv", "code": code}
        t0 = time.perf_counter()
        app = await modal.App.lookup.aio(self.APP_NAME, create_if_missing=True)
        sandbox = await modal.Sandbox.create.aio(app=app, timeout=int(timeout_s) + 30)
        try:
            process = await sandbox.exec.aio(
                "python3", "-c", code, timeout=int(timeout_s)
            )
            await process.wait.aio()
            stdout = await process.stdout.read.aio()
            stderr = await process.stderr.read.aio()
            exit_code = process.returncode
            sandbox_id = getattr(sandbox, "object_id", None)
        finally:
            with contextlib.suppress(Exception):
                await sandbox.terminate.aio()
        return ProviderResponse(
            request=request,
            raw_response={
                "sandbox_id": sandbox_id,
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": exit_code,
            },
            results=_rows(stdout, stderr, exit_code),
            units_consumed=round(time.perf_counter() - t0, 3),
        )


class RunloopAdapter(ProviderAdapter):
    """Runloop: devboxes with an agent-native positioning.

    Retired 2026-11-17, when the company wound down. The class stays so the
    batches it produced remain attributable to a named adapter and its
    recorded price. Its SDK is no longer a dependency of this package, so
    running it needs `pip install runloop-api-client` and a service that
    still answers."""

    name = "runloop"
    cost_per_unit_usd = 0.000088  # 2 CPU x $0.00003/s + 4 GB x $0.000007/s (standard devbox)
    unit = "second"
    pricing_ref = "https://www.runloop.ai/pricing, 2026-08 — published per-resource rates summed for the standard devbox (2 CPU, 4 GB)"

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "RUNLOOP_API_KEY")

    def config(self) -> dict:
        return {
            **super().config(),
            "endpoint": "runloop SDK (devboxes, default blueprint)",
            "params": {"entry": "python3 -c, base64-wrapped"},
        }

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        from runloop_api_client import AsyncRunloop

        code = task.input["code"]
        request = {"sdk": "runloop", "entry": "python3 -c (base64-wrapped)", "code": code}
        client = AsyncRunloop()
        devbox = None
        t0 = time.perf_counter()
        try:
            devbox = await client.devboxes.create_and_await_running()
            result = await client.devboxes.execute_sync(
                devbox.id, command=python_command(code)
            )
            stdout, stderr = result.stdout, result.stderr
            exit_code = result.exit_status
        finally:
            if devbox is not None:
                with contextlib.suppress(Exception):
                    await client.devboxes.shutdown(devbox.id)
            with contextlib.suppress(Exception):
                await client.close()
        return ProviderResponse(
            request=request,
            raw_response={
                "devbox_id": devbox.id if devbox else None,
                "stdout": stdout,
                "stderr": stderr,
                "exit_status": exit_code,
            },
            results=_rows(stdout, stderr, exit_code),
            units_consumed=round(time.perf_counter() - t0, 3),
        )
