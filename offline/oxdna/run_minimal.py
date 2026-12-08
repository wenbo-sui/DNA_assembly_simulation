"""最小示例：两条互补 10-nt 单链的生成 → MC 弛豫 → MD 模拟。

用法：
    poetry run python offline/oxdna/run_minimal.py [--box 20] [--out output/minimal]

流程：
    1. 把 input/ 下的 topology 和输入文件复制到运行目录
    2. confGenerator 随机放置链 → generated.dat
    3. oxDNA (MC) 弛豫        → relaxed.dat
    4. oxDNA (MD) 正式模拟     → trajectory.dat / energy.dat / last_conf.dat
    5. 读 energy.dat 打印简单统计
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
INPUT_DIR = HERE / "input"
OXDNA_BIN = ROOT / "project" / ".oxdna" / "build" / "bin"
INPUT_FILES = ["topology.top", "generator.in", "relax.in", "md.in"]


def run(cmd: list[str], cwd: Path, log_name: str) -> None:
    print(f"$ {' '.join(cmd)}")
    log_path = cwd / log_name
    with log_path.open("w") as log:
        result = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        print(log_path.read_text()[-2000:], file=sys.stderr)
        sys.exit(f"命令失败（返回码 {result.returncode}），完整日志见 {log_path}")


def read_energy(path: Path) -> pd.DataFrame:
    # oxDNA energy 文件列：time, potential, kinetic, total（每粒子，模拟单位）
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, :4]
    df.columns = ["time", "potential", "kinetic", "total"]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--box", type=float, default=20.0, help="立方盒子边长（模拟单位，1 ≈ 0.85 nm）")
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "minimal", help="运行目录")
    args = parser.parse_args()

    for exe in ("confGenerator", "oxDNA"):
        if not (OXDNA_BIN / exe).exists():
            sys.exit(f"找不到 {OXDNA_BIN / exe}，请先编译 oxDNA（见 README）")

    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in INPUT_FILES:
        shutil.copy(INPUT_DIR / name, out / name)

    run([str(OXDNA_BIN / "confGenerator"), "generator.in", str(args.box)], out, "generate.log")
    run([str(OXDNA_BIN / "oxDNA"), "relax.in"], out, "relax.log")
    run([str(OXDNA_BIN / "oxDNA"), "md.in"], out, "md.log")

    energy = read_energy(out / "energy.dat")
    print("\nMD 能量（每核苷酸，模拟单位）：")
    print(energy.describe().loc[["mean", "std", "min", "max"]].to_string())
    print(f"\n最终势能: {energy['potential'].iloc[-1]:.4f}")
    print(f"输出目录: {out}")


if __name__ == "__main__":
    main()
