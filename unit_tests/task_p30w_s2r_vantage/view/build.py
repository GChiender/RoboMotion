from pathlib import Path
import sys
from s2r_vantage.view import render
src=Path(sys.argv[1])
page=render(src/'实验')
assert page==render(src/'实验')
with (src/'analysis.html').open('x')as f:f.write(page)
