"""Load the isolated simulation binding, with source/core fingerprint checks."""

from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import sysconfig

from demo.dual_tcp_planning.config import ROOT

BUILD = ROOT / "build/tcp_no_collision"


def fingerprint():
    import vamp._core._core_ext as core
    paths = list((ROOT / "demo/tcp_curve_tracking/native").glob("*"))
    paths += list((ROOT / "vamp/src/impl/vamp").rglob("*.hh"))
    paths += [ROOT / f"robot_artifacts/psi_r1/{kind}/include/vamp/robots/{name}.hh"
              for kind, name in (("waist_18dof", "psi_r1_waist18"), ("trajectory_18dof", "psi_r1_trajectory18"))]
    paths += [Path(core.__file__)]
    digest = hashlib.sha256(sysconfig.get_config_var("SOABI").encode())
    for path in sorted(paths):
        if path.is_file():
            digest.update(str(path).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


@lru_cache(maxsize=1)
def load_backend():
    path = BUILD / ("_tcp_no_collision" + sysconfig.get_config_var("EXT_SUFFIX"))
    manifest = BUILD / "manifest.json"
    instruction = "请先运行 python demo/tcp_curve_tracking/build_no_collision.py 构建仿真后端"
    if not path.is_file() or not manifest.is_file():
        raise RuntimeError(instruction)
    metadata = json.loads(manifest.read_text())
    if metadata["source_sha256"] != fingerprint() or metadata["binary_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise RuntimeError("无碰撞仿真后端已过期；" + instruction)
    spec = importlib.util.spec_from_file_location("_tcp_no_collision", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
