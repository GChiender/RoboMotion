from probe_contact import run
from arc_contact import Contact
from trials import cases

if __name__=="__main__":
    run(Contact, ["contact"], cases("seam"))
