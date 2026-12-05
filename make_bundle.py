"""Build the submission bundle from a training run.

    python make_bundle.py runs/A --name ABC123                 # your NEPTUN code
    python make_bundle.py runs/A --name ABC123 --checkpoint checkpoints/step_08000000.pt
    python make_bundle.py runs/A_final --name ABC123 --play-config configs/play_rules.json

Creates bundles/<NAME>/ and bundles/<NAME>.zip with
    main.py, kit.py     unmodified copies of the starter kit
    agent.py            loads the network and plays greedily
    rovers/             the inference modules (numpy + torch only)
    model.pt            the chosen checkpoint
    config.json         the run's config, plus the play-time overrides if given
    SOURCE.txt          which run, checkpoint and overrides the bundle comes from

Then validate:  akaiwa validate bundles/<NAME>.zip
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from rovers.config import Config

HERE = Path(__file__).parent
INFERENCE_MODULES = ["__init__.py", "constants.py", "config.py", "encoding.py",
                     "actions.py", "networks.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--name", required=True, help="your NEPTUN code")
    ap.add_argument("--checkpoint", default="model.pt")
    ap.add_argument("--out", default="bundles")
    ap.add_argument("--play-config", help="JSON of fields to override at play time "
                                          "(e.g. configs/play_rules.json)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    bundle = Path(args.out) / args.name
    if bundle.exists():
        shutil.rmtree(bundle)
    (bundle / "rovers").mkdir(parents=True)

    for name in ("main.py", "kit.py", "agent.py"):
        shutil.copy(HERE / "bundle_files" / name, bundle / name)
    for name in INFERENCE_MODULES:
        shutil.copy(HERE / "rovers" / name, bundle / "rovers" / name)
    shutil.copy(run_dir / args.checkpoint, bundle / "model.pt")
    # the run's config, with the play-time rules added if asked
    cfg = Config.load(run_dir / "config.json")
    source = f"run: {run_dir}\ncheckpoint: {args.checkpoint}\n"
    if args.play_config:
        cfg = cfg.with_overrides(args.play_config)
        source += f"play-time overrides ({args.play_config}):\n{Path(args.play_config).read_text()}"
    cfg.save(bundle / "config.json")
    (bundle / "SOURCE.txt").write_text(source)

    zip_path = shutil.make_archive(str(bundle), "zip", root_dir=bundle.parent, base_dir=args.name)
    size_mb = Path(zip_path).stat().st_size / 1e6
    print(f"bundle: {bundle}  zip: {zip_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
