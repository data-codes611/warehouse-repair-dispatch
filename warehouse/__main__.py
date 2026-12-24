from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess

from .inputs.waves import generate


out = Path("output")
bin_dir = out / "build"
seeds = range(101, 106)
workers = min(len(seeds), os.cpu_count() or 1)


def executable(name):
    return bin_dir / (name + (".exe" if os.name == "nt" else ""))


def build(src):
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Iwarehouse",
            src,
            "-o",
            executable(src.stem),
        ],
        check=True,
    )


def fit(seed):
    (out / "fit" / str(seed)).mkdir(parents=True, exist_ok=True)
    subprocess.run([executable("train"), str(seed)], check=True)


def combine():
    for filename in (
        "event.dat",
        "paired.dat",
        "channels.dat",
        "probes.csv",
        "learning.csv",
    ):
        with (out / filename).open("w") as dest:
            for seed in seeds:
                with (out / "fit" / str(seed) / filename).open() as src:
                    if seed != seeds.start and filename.endswith(".csv"):
                        next(src)
                    dest.writelines(src)


def evaluate(src):
    subprocess.run([executable(src.stem)], check=True)


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    bin_dir.mkdir(parents=True, exist_ok=True)
    generate()
    evaluators = sorted(Path("warehouse/evaluation").glob("*.cpp"))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(build, [Path("warehouse/learning/train.cpp"), *evaluators]))
        list(pool.map(fit, seeds))
        combine()
        list(pool.map(evaluate, evaluators))

    from .analysis.results import calculate

    calculate()


if __name__ == "__main__":
    main()
