"""Reproduce all offline measurements into an unused local directory."""
import sys
from pathlib import Path
from . import still_raw,still_extent,still_cases,still_novelty,still_prefix,still_score


def reproduce(out):
    if out.exists():
        raise FileExistsError(out)
    still_raw.main(out,'D1')
    still_extent.main(out,'D1')
    still_cases.src.dump(out/'干预登记.json',still_cases.freeze(out))
    still_raw.main(out,'D2')
    still_extent.main(out,'D2')
    still_cases.main(out)
    for batch in ('D1','D2'):
        still_novelty.main(out,batch)
    still_prefix.prefix(out)
    still_prefix.benchmark(out)
    still_score.main(out)


if __name__=='__main__':
    reproduce(Path(sys.argv[1]))
