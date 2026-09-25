#!/usr/bin/env python3
"""
QuickAtlas — Napari-based brain atlas registration.

Usage:
    python main.py
    python main.py --ccf ../ccf_data
    python main.py --target overview.nd2 --input zstack.nd2
    python main.py --project mysample.quickatlas
    python main.py --affine params_affine.json --markers params_markers.json
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description="QuickAtlas v13")
    parser.add_argument("--ccf", default="../ccf_data",
                        help="Path to CCF atlas data (default: ../ccf_data)")
    parser.add_argument("--target", default=None,
                        help="Path to target image (.nd2 / .tif / .png)")
    parser.add_argument("--input", default=None,
                        help="Path to input Z-stack (.nd2 / .tif / .png)")
    parser.add_argument("--project", default=None,
                        help="Path to .quickatlas project file (loads paths + params)")
    parser.add_argument("--affine", default=None,
                        help="Path to affine JSON (batch; skipped if --project set)")
    parser.add_argument("--markers", default=None,
                        help="Path to markers JSON (batch; skipped if --project set)")
    args = parser.parse_args()

    from src.ui.app import NapariAtlasApp

    app = NapariAtlasApp(
        ccf_path=args.ccf,
        target_path=args.target,
        input_path=args.input,
        project_path=args.project,
        affine_path=args.affine,
        markers_path=args.markers,
    )
    app.run()


if __name__ == "__main__":
    main()
