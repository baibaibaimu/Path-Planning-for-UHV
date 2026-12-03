"""Entry points for the packaged valve-hall experiments."""
from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "04-算法设计与实现" / "清扫臂覆盖训练工程_20261104"
EVIDENCE = ROOT / "06-论文写作" / "2026-11-10-小论文实验验证" / "实验记录"
FIXED = EVIDENCE / "面积栅格加权复算"
MULTI = EVIDENCE / "多梁网纯强化学习_20261126"
V2 = MULTI / "stability_v2"
NOV28 = MULTI / "rl_evidence_20261128"
SEEDS = (101, 202, 303)
RUNS = ROOT / "runs"
sys.dont_write_bytecode = True


def run(path, *args):
    subprocess.run([sys.executable, "-B", str(path), *map(str, args)], check=True)


def load(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def new_output(path):
    path = path.resolve()
    if path == ROOT or any(parent == ROOT and path.relative_to(parent).parts[0] not in ("runs",)
                           for parent in path.parents):
        raise ValueError("Select an output under runs/ or outside the extracted package")
    path.mkdir(parents=True, exist_ok=False)
    return path


def stage_suite(source, target):
    shutil.copyfile(source / "suite.json", target / "suite.json")
    shutil.copytree(source / "maps", target / "maps")


def command_check(args):
    output = new_output(args.out)
    sys.path[:0] = [str(ENGINE), str(EVIDENCE / "顶部梁网环境_上下分区")]
    from valve_rl.runner import validate_completed_run
    from valve_rl.config import load_config
    _, digest = validate_completed_run(load_config(ENGINE / "configs" / "arm2.yaml"),
                                       ENGINE / "outputs" / "arm2", "full", 101)
    print(f"Original source checkpoint verified: {digest}", flush=True)
    bench = load(NOV28 / "online_learning" / "fixed_route_latency.py")
    bench.ENGINE, bench.HERE, bench.REPETITIONS = ENGINE, output, args.repetitions
    bench.run()


def command_train(args):
    output = new_output(args.out)
    stage_suite(V2, output)
    for seed in args.seeds:
        run(MULTI / "train_multimap.py", "--engine", ENGINE, "--out", output, "train",
            "--seed", seed, "--steps", args.steps, "--validate-every", args.validate_every,
            "--feature-mode", "without_onward")


def command_evaluate(args):
    source, output = args.source.resolve(), new_output(args.out)
    stage_suite(source, output)
    for seed in args.seeds:
        name = f"seed_{seed}"
        (output / name).mkdir()
        for file in ("selected_model.pt", "complete.json"):
            shutil.copyfile(source / name / file, output / name / file)
    run(MULTI / "train_multimap.py", "--engine", ENGINE, "--out", output,
        "evaluate", "--seeds", *args.seeds)


def command_milp(args):
    output = new_output(args.out)
    params = ["--root", ENGINE, "--areas", FIXED / "area_templates.json", "--seconds", args.seconds,
              "--out", output / "milp_result.json"]
    if args.warm_start == "archived":
        params += ["--seed-report", FIXED / "raster_routes.json"]
    run(FIXED / "solve_directed_route.py", *params)


def command_fit(args):
    output = new_output(args.out)
    teacher = args.teacher or FIXED / "raster_routes.json"
    run(FIXED / "fit_route_policy.py", "--root", ENGINE, "--areas", FIXED / "area_templates.json",
        "--teacher", teacher.resolve(), "--out", output, "--device", args.device,
        "--max-updates", args.updates)


def command_learning(args):
    output = new_output(args.out)
    sys.path[:0] = [str(MULTI), str(ENGINE)]
    study = load(NOV28 / "online_learning" / "run_online_evidence.py")
    study.OUT = output
    study.prepare()
    study.online()
    if not args.weights_only:
        for method in study.BASELINES:
            study.baseline(method, 1, 0)
        study.summarize()


def command_disturbance(args):
    output = new_output(args.out)
    source = NOV28 / "disturbance"
    study = load(source / "run_disturbance.py")
    for name in ("run_disturbance.py", "test_disturbance.py"):
        shutil.copyfile(source / name, output / name)
    study.HERE = output
    study.prepare()
    study.evaluate()
    study.audit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)

    def setup(name, function):
        entry = modes.add_parser(name)
        entry.add_argument("--out", type=Path, default=RUNS / name)
        entry.set_defaults(function=function)
        return entry

    setup("check", command_check).add_argument("--repetitions", type=int, default=2)
    train = setup("train", command_train)
    train.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=[101])
    train.add_argument("--steps", type=int, default=100000)
    train.add_argument("--validate-every", type=int, default=20000)
    evaluate = setup("evaluate", command_evaluate)
    evaluate.add_argument("--source", type=Path, default=V2)
    evaluate.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=list(SEEDS))
    milp = setup("milp", command_milp)
    milp.add_argument("--seconds", type=int, default=90)
    milp.add_argument("--warm-start", choices=("archived", "source"), default="archived")
    fit = setup("fit", command_fit)
    fit.add_argument("--teacher", type=Path)
    fit.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    fit.add_argument("--updates", type=int, default=100)
    setup("learning", command_learning).add_argument("--weights-only", action="store_true")
    setup("disturbance", command_disturbance)
    args = parser.parse_args()
    if any(getattr(args, key, 1) < 1 for key in ("steps", "validate_every", "seconds", "updates", "repetitions")):
        parser.error("Numeric budgets must be positive")
    args.function(args)


if __name__ == "__main__":
    main()

