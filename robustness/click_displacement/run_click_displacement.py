"""
Retrain with displaced training clicks and evaluate on the clean test points (training: several hours).

    python run_click_displacement.py --sigma 5
"""
from __future__ import annotations

import argparse

import annotation_noise as A


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sigma", type=float, default=5.0, help="noise per axis, in pixels (paper: 5)")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    A.check_setup()
    tag = f"sigma{args.sigma:g}"
    A.JIT.update(sigma=args.sigma, seed=0, radius=25.0)
    checkpoint = A.run_arm(tag, A.G.TILE_INDEX, seed=args.seed, dataset_factory=A.JitteredTileDataset)
    A.evaluate_arm(tag, checkpoint)
    print(A.collect_arms({f"sigma {args.sigma:g} px": tag}).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
