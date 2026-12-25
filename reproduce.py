"""Everything of the study with one command: ``uv run python reproduce.py``.

The supplementary runs, then the main ones, the step times and the report. Finished parts are
kept, so with the committed ones only the report is written again.
"""

from magsep.experiment import main
from magsep_supplement.run import run_all

if __name__ == "__main__":
    run_all()
    main()
