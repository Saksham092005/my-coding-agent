import json
import os
import selectors
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from time import monotonic
from uuid import uuid4

from myagent.core.executor import Tool, ToolError, ToolRegistry

SANDBOX = Path("/usr/bin/sandbox-exec")
MAX_OUTPUT_BYTES = 16_000
COMMAND_TIMEOUT = 20
PROBE_TIMEOUT = 5
PROBE_SUCCESS = "Sandbox verified"

# Run with the same profile as commands, against canaries created by the parent.
PROBE = """
print('Python started; loading probe modules', flush=True)
import os
import socket
import sys
from pathlib import Path

outside, workspace, scratch, port = sys.argv[1:]

def denied(label, action):
    print(f'Checking {label}', flush=True)
    try:
        action()
    except PermissionError:
        return
    raise RuntimeError(f'The sandbox unexpectedly allowed {label}')

def connect():
    with socket.socket() as connection:
        connection.connect(('127.0.0.1', int(port)))

def fork():
    child = os.fork()
    if child == 0:
        os._exit(0)
    os.waitpid(child, 0)

def spawn():
    os.waitpid(os.posix_spawn('/usr/bin/true', ['/usr/bin/true'], {}), 0)

print('Checking workspace reads', flush=True)
list(Path(workspace).parent.iterdir())
denied('outside file reads', Path(outside).read_bytes)
denied('outside file writes', lambda: Path(outside).write_bytes(b'outside'))
denied('workspace writes', lambda: Path(workspace).write_bytes(b'workspace'))
denied('network access', connect)
denied('fork', fork)
denied('posix_spawn', spawn)
print('Checking scratch writes', flush=True)
Path(scratch).write_bytes(b'scratch')
print('Sandbox verified', flush=True)
"""


class CommandSandbox:
    def __init__(self, workspace: Path, approve: Callable[[str], bool]):
        self.workspace = workspace
        self.approve = approve
        self.path = os.pathsep.join((str(Path(sys.executable).parent), "/usr/bin", "/bin", "/usr/sbin"))

    @staticmethod
    def available() -> bool:
        return sys.platform == "darwin" and SANDBOX.is_file()

    def _profile(self, scratch: Path) -> str:
        python_prefix = Path(sys.base_prefix)
        python_launcher = Path(sys.executable)
        runtime = sorted({
            "/System/Library", "/usr/lib", "/usr/bin", "/bin", "/usr/sbin", "/sbin",
            "/System/Cryptexes/OS", "/System/Volumes/Preboot/Cryptexes/OS",
            "/private/preboot/Cryptexes/OS", "/private/var/db/dyld",
            "/Library/Apple/usr/lib",
            str(python_prefix.resolve()),
            str(python_launcher.resolve().parent),
        })
        runtime_paths = " ".join(f"(subpath {json.dumps(path, ensure_ascii=False)})" for path in runtime)
        traversal_paths = sorted({self.workspace, scratch, python_prefix, python_prefix.resolve(),
                                  python_launcher.parent, python_launcher.resolve().parent})
        ancestors = " ".join(f"(path-ancestors {json.dumps(str(path), ensure_ascii=False)})"
                             for path in traversal_paths)
        workspace = json.dumps(str(self.workspace), ensure_ascii=False)
        temporary = json.dumps(str(scratch), ensure_ascii=False)
        return f"""(version 1)
(deny default)
(allow process-exec sysctl-read)
(deny process-fork network*)
(allow file-read* file-map-executable file-test-existence {runtime_paths} (subpath {workspace}))
; dyld opens these directories while locating the shared cache. Literal rules do not grant access below them.
(allow file-read* file-test-existence
  (literal "/") (literal "/System") (literal "/System/Volumes")
  (literal "/System/Cryptexes") (literal "/System/Volumes/Preboot")
  (literal "/System/Volumes/Preboot/Cryptexes")
  (literal "/private/preboot") (literal "/private/preboot/Cryptexes"))
; CPython's framework launcher uses realpath, which queries metadata along each directory component.
(allow file-read-metadata file-test-existence {ancestors} (literal "/System/Volumes/Data"))
(allow system-mac-syscall (mac-policy-name "vnguard"))
(allow file-read* (literal "/dev/null") (literal "/dev/urandom"))
(allow file-read* file-write* (subpath {temporary}))
(deny file-read-data file-map-executable (regex #"/\\.git(/|$)" #"/\\.env([./]|$)"))
"""

    def _invoke(self, argv: list[str], scratch: Path, timeout: float) -> tuple[int, str]:
        environment = {"PATH": self.path, "HOME": str(scratch), "TMPDIR": str(scratch),
                       "LC_ALL": "C", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
        deadline = monotonic() + timeout
        try:
            with subprocess.Popen([str(SANDBOX), "-p", self._profile(scratch), *argv],
                                  cwd=self.workspace, env=environment, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
                try:
                    output = bytearray()
                    with selectors.DefaultSelector() as selector:
                        selector.register(process.stdout, selectors.EVENT_READ)
                        while True:
                            remaining = deadline - monotonic()
                            if remaining <= 0 or not selector.select(remaining):
                                raise ToolError(f"Sandboxed command timed out after {timeout:g} seconds.")
                            data = os.read(process.stdout.fileno(), 4096)
                            if not data:
                                break
                            output.extend(data)
                            if len(output) > MAX_OUTPUT_BYTES:
                                raise ToolError("Sandboxed command stopped after exceeding its output limit.\n"
                                                + output[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace"))
                    return process.wait(timeout=max(0, deadline - monotonic())), output.decode("utf-8", errors="replace")
                except BaseException:
                    process.kill()
                    raise
        except subprocess.TimeoutExpired as error:
            raise ToolError(f"Sandboxed command timed out after {timeout:g} seconds.") from error
        except OSError as error:
            raise ToolError(f"Cannot start the macOS command sandbox: {error}") from error

    def _verify(self, directory: Path, scratch: Path) -> None:
        # A successful connection would be meaningful because the parent is listening.
        outside = directory / "outside"
        outside.write_bytes(b"canary")
        workspace_canary = self.workspace / f".myagent-sandbox-{uuid4().hex}"
        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen()
                result, output = self._invoke(
                    [str(Path(sys.executable).resolve()), "-I", "-S", "-B", "-c", PROBE,
                     str(outside), str(workspace_canary),
                     str(scratch / "inside"), str(listener.getsockname()[1])], scratch, PROBE_TIMEOUT,
                )
        except OSError as error:
            raise ToolError(f"Cannot verify the command sandbox: {error}") from error
        finally:
            workspace_canary.unlink(missing_ok=True)
        lines = output.splitlines()
        if result != 0 or not lines or lines[-1] != PROBE_SUCCESS:
            status = f"exit status {result}"
            if result < 0:
                status = f"terminated by {signal.Signals(-result).name}"
            detail = output.strip() or "Python produced no diagnostic output."
            raise ToolError(f"Command sandbox verification failed ({status}).\n{detail}")
        (scratch / "inside").unlink()

    def _run(self, argv: list[str] | None) -> str:
        with tempfile.TemporaryDirectory(prefix="myagent-command-") as temporary:
            directory = Path(temporary).resolve()
            scratch = directory / "scratch"
            scratch.mkdir()
            self._verify(directory, scratch)
            if argv is None:
                return "Sandbox verified. Workspace writes, outside file access, networking, and child processes were blocked."
            status, output = self._invoke(argv, scratch, COMMAND_TIMEOUT)
            if status:
                raise ToolError(f"Command exited with status {status}.\n{output}".rstrip())
            return output or "Command completed with no output."

    def check(self) -> str:
        if not self.available():
            raise ToolError("The terminal sandbox requires macOS sandbox-exec.")
        return self._run(None)

    def run(self, command: str) -> str:
        try:
            argv = shlex.split(command)
        except ValueError as error:
            raise ToolError(f"Cannot parse command: {error}") from error
        if not argv or any("\0" in argument for argument in argv):
            raise ToolError("Provide a command with ordinary text arguments.")
        if not self.available():
            raise ToolError("The terminal sandbox requires macOS sandbox-exec.")
        if "/" in argv[0]:
            executable = Path(argv[0])
            argv[0] = str(self.workspace / executable)
        else:
            executable = shutil.which(argv[0], path=self.path)
            if executable is None:
                raise ToolError(f"Executable not found: {argv[0]}")
            argv[0] = executable
        if not self.approve(shlex.join(argv)):
            raise ToolError("The user declined the command.")
        return self._run(argv)


def register_terminal(tools: ToolRegistry, sandbox: CommandSandbox) -> None:
    if sandbox.available():
        tools.register(Tool("run_command", "Run an approved command in a read-only macOS workspace sandbox.",
                            {"command": "Executable and arguments. No shell expansion or pipelines."}, sandbox.run))
