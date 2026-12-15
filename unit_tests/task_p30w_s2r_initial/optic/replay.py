"""Rebuild the entire image-only lock in an isolated test directory."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from s2r_initial import optic,optic_lock,optic_loop
from s2r_initial.optic_score import validate
optic.offline()
with TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
    out=Path(temp)
    optic.main(out)
    optic_loop.main(out)
    optic_lock.main(out)
    validate(out)
    print('OK deterministic reconstruction of full image-only lock')
