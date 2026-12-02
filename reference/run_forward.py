"""Run the paper's PHREEQC input decks and prepare inputs for the inversions."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess

import pandas as pd


HERE = Path(__file__).resolve().parent
CASE = re.compile(r"(R0|R1a|R1b|R2)_v([\d.]+)_k([\d.]+)_flux(?:_long)?")


def extract_inventory(path, volume, cells):
    table = pd.read_csv(path, sep=r"\s+")
    transport = table.loc[
        (table["state"] == "transp") & (table["step"] > 0) & table["cell"].between(1, cells)
    ]
    scale = volume / cells
    records = []
    outflow = previous = 0.0
    for _, group in transport.groupby(["sim", "step"], sort=True):
        if len(group) != cells or group["cell"].nunique() != cells:
            raise ValueError(f"Incomplete transport step in {path}")
        day = group["seconds"].max() / 86400
        outlet = group.sort_values("cell").iloc[-1]
        outflow += previous * scale
        previous = outlet.aqC
        injected = 0.01 * min(day, 1.0)
        water = group["aqC"].sum() * scale
        solid = group["calcite"].sum() * scale
        records.append(dict(day=day, effluent_day=day + scale / 2, aq=water,
                            solid=solid, out=outflow, injected=injected,
                            closure=water + solid + outflow - injected,
                            DIC=outlet.aqC / outlet.water / 0.01,
                            tracer=outlet.tracer / 0.001, pH=outlet.pH))
    if not records or abs(records[-1]["day"] - 3) > 1e-9:
        raise ValueError(f"Missing final transport step in {path}")
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phreeqc", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append", help="Input deck stem, repeatable.")
    selection.add_argument("--grid-check", action="store_true", help="Run the separate 48-cell check.")
    parser.add_argument("--timeout", type=float, default=1200, help="Maximum seconds per input deck.")
    args = parser.parse_args()
    executable, database = args.phreeqc.resolve(), args.database.resolve()
    if not executable.is_file() or not database.is_file():
        parser.error("--phreeqc and --database must point to existing files.")
    inputs = {path.stem: path for path in sorted((HERE / "inputs").glob("*.pqi"))}
    names = args.case or list(inputs)
    if args.grid_check:
        inputs, names = {"grid48": HERE / "grid48/input.pqi"}, ["grid48"]
    if len(set(names)) != len(names) or set(names) - inputs.keys():
        parser.error("Provide unique case names from reference/inputs.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(database, args.output_dir / "phreeqc.dat")
    summary = []
    for name in sorted(names):
        if name == "grid48":
            family, volume, rate, cells = "R1a", 1.0, 0.01, 48
        else:
            family, volume, rate = CASE.fullmatch(name).groups()
            volume, rate, cells = float(volume), float(rate), 24
        folder = args.output_dir / "reference_runs" / name
        folder.mkdir(parents=True)
        shutil.copyfile(inputs[name], folder / "input.pqi")
        with (folder / "execution.log").open("wb") as log:
            subprocess.run(
                [str(executable), "input.pqi", "output.out", "../../phreeqc.dat"],
                cwd=folder, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                timeout=args.timeout, check=True,
            )
        result = extract_inventory(folder / "selected.tsv", volume, cells)
        closure = float((result.closure / 0.01).abs().max())
        if closure >= 1e-5 or result.solid.min() < -1e-10:
            raise ValueError(f"Carbon balance check failed: {name} ({closure:g})")
        result.to_csv(folder / "mass_and_observation.csv", index=False)
        summary.append(dict(id=name, family=family, volume=volume, rate=rate,
                            alpha={"R0": 0.0, "R1a": 0.02, "R1b": 0.1, "R2": 0.02}[family],
                            hetero=family == "R2", status="complete", max_relative_closure=closure,
                            min_aq=result.aq.min(), min_solid=result.solid.min(),
                            final_z=result.solid.iloc[-1] / 0.01))
        print(name, flush=True)
    results = args.output_dir / "results"
    results.mkdir()
    pd.DataFrame(summary).to_csv(results / "reference_cases.csv", index=False)


if __name__ == "__main__":
    main()
