"""Cancellable local client for the independent mesh collision checker."""

from pathlib import Path
import json
import select
import subprocess
import sys
import tempfile
import time

from data import ROOT

SRDF_PATH = ROOT / "robot_description/psi_r1/urdf/Psi_R1.waist18.srdf"
MESH_URDF_PATH = ROOT / "robot_description/psi_r1/urdf/Psi_R1.visual_collision.urdf"


def verify_mesh_reference():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from robot_description.psi_r1.prepare_visual_collision import verify
    return verify()


class Cancelled(RuntimeError):
    pass


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled("已取消")


class MeshClient:
    def __init__(self, cancel=None, python=None, urdf=MESH_URDF_PATH):
        self.cancel = cancel
        if Path(urdf).resolve() == MESH_URDF_PATH:
            verify_mesh_reference()
        executable = Path(python) if python else ROOT / "build/cricket-env/bin/python"
        if not executable.is_file():
            raise RuntimeError("缺少 Coal 审计环境。请准备 build/cricket-env 或设置 --mesh-python。")
        self.stderr = tempfile.TemporaryFile(mode="w+t")
        self.process = subprocess.Popen([str(executable), "-u", str(Path(__file__).with_name("mesh_worker.py"))],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
                                        text=True, bufsize=1)
        try:
            self.info = self.call({"action": "init", "urdf": str(urdf), "srdf": str(SRDF_PATH)})
            self.info['geometry_reference'] = 'visual_obj' if Path(urdf).resolve() == MESH_URDF_PATH else 'custom_urdf'
            self.context = None
            self.context_key = None
        except BaseException:
            self.close()
            raise

    def call(self, request):
        check_cancel(self.cancel)
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        started = time.monotonic()
        while True:
            check_cancel(self.cancel)
            if self.process.poll() is not None:
                self.stderr.seek(0)
                raise RuntimeError("Mesh 审计进程退出：" + self.stderr.read()[-2000:])
            if time.monotonic() - started > 120:
                raise RuntimeError("Mesh 审计请求超时")
            if not select.select([self.process.stdout], [], [], .1)[0]:
                continue
            line = self.process.stdout.readline()
            try:
                result = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in result:
                raise RuntimeError(result["error"])
            return result["result"]

    def check(self, names, configurations):
        return self.call({"action": "check", "names": list(names), "configurations": configurations.tolist()})

    def configure(self, case):
        key = (tuple(case.full_names), tuple(case.active), tuple(case.full_start))
        if key == self.context_key:
            return self.context
        self.context = self.call({"action": "configure", "names": list(case.full_names),
                                  "active": list(case.active), "reference": case.full_start.tolist()})
        self.context_key = key
        return self.context

    def inspect(self, names, configuration, pair):
        return self.call({"action": "inspect", "names": list(names), "configuration": configuration.tolist(), "pair": list(pair)})

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
