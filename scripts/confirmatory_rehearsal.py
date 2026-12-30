"""A reduced run of the whole confirmatory pipeline on the stand-ins (no held-out family).

Every tenth replicate of every cell of the five stand-in arms (12,000 datasets), written with the
same runner, then read by scripts/confirmatory_report.py. Its purpose is to check the pipeline end
to end and the positive control (method 6 on SG4, whose prior is the posterior's, should miss at
about 0.05); its figures are not results of the study.

Usage: python scripts/confirmatory_rehearsal.py results/raw/rehearsal [workers]
"""

import sys

from offcal import confirmatory as cf


def main() -> None:
    out = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = [(j, r) for j in range(len(cf.N_GRID)) for r in range(0, cf.R, 10)]
    for arm in cf.STANDINS:
        for i in range(len(cf.EPS_GRID)):
            cf.run_part(arm, i, out, workers=workers, jobs=jobs)


if __name__ == "__main__":
    main()
