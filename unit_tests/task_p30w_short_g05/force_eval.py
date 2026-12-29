from pathlib import Path
import sys
from trials import simulate, prepare
from scan_join import finish
from baseline.short_history import observe


def details(job):
    data, w, after, stand = prepare(job)
    try:
        result = observe(w, after, stand)
    except ValueError as e:
        if str(e) != "unexpected contact":
            raise
        data, w, after, stand = prepare(job)
        result = finish(w, after, stand)
        result.update(
            outcome="unexpected_contact", stopped=None, error=None, second_deg=None
        )
    return dict(**data, **result)


if __name__ == "__main__":
    simulate(Path(sys.argv[1]), sys.argv[2], sys.argv[3:], func=details)
