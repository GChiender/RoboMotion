from probe_contact import run, Joined
from trials import cases

if __name__=="__main__":
    run(Joined, ["joined"], cases("seam"))
