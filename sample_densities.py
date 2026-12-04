import microscan_densitometer as md

import argparse
from datetime import datetime

def main():
    parser = argparse.ArgumentParser(description="Calculate intrinsic camera parameters.")
    parser.add_argument(
        "--filename",
        type=str,
        default=None,
        help="Name of the exported csv file"
    )

    args = parser.parse_args()

    if not args.filename:
        filename = datetime.now().strftime("measurement_%Y-%m-%d_%H-%M-%S.csv")

    else:
        filename = args.filename

    md.measure_single_density(filename)

if __name__ == "__main__":
    main()
