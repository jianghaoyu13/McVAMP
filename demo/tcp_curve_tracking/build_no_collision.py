"""Build the demo-only native backend without reinstalling or modifying VAMP."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import sysconfig

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from demo.tcp_curve_tracking.no_collision import BUILD, ROOT, fingerprint


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    package = importlib.util.find_spec("nanobind")
    dependency = Path(package.origin).parent if package else BUILD / "deps/nanobind"
    if not (dependency / "cmake/nanobind-config.cmake").is_file():
        raise SystemExit("缺少 nanobind。请用当前 Python 安装 nanobind==3.1.0 到 build/tcp_no_collision/deps，再重试。")
    candidates = list((ROOT / "vamp/build").glob("*/_deps/pdqsort-src"))
    candidates += [ROOT / "build/experiments/_deps/pdqsort-src"]
    pdq = next((p for p in candidates if (p / "pdqsort.h").is_file()), None)
    if pdq is None:
        raise SystemExit("缺少 VAMP 的 pdqsort 构建依赖，请先构建当前 VAMP。")
    source = ROOT / "demo/tcp_curve_tracking/native"
    cmake = BUILD / "cmake"
    subprocess.run(["cmake", "-S", str(source), "-B", str(cmake), "-DCMAKE_BUILD_TYPE=Release",
        "-DPython_EXECUTABLE=" + sys.executable, "-Dnanobind_DIR=" + str(dependency / "cmake"),
        "-DPDQSORT_INCLUDE_DIR=" + str(pdq), "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=" + str(BUILD)], check=True)
    subprocess.run(["cmake", "--build", str(cmake), "--parallel", "2"], check=True)
    binary = BUILD / ("_tcp_no_collision" + sysconfig.get_config_var("EXT_SUFFIX"))
    manifest = {"source_sha256": fingerprint(), "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                "python": sys.executable, "collision_check_status": "skipped", "scope": "simulation only"}
    (BUILD / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("无碰撞仿真后端已构建：", binary)


if __name__ == "__main__":
    main()
