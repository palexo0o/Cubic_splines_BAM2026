Cubic smoothing splines

Install:   pip install numpy scipy matplotlib

Run from inside the code folder:
  python demo.py          one short standalone example with a plot
  python checks.py        solver tests against SciPy, and timings
  python experiments.py   all figures and numbers in the report
                          (writes ../fig/ and results.json)

code/smoothing_spline.py  the method, imported by checks.py and experiments.py

PDFs (from the top folder):  latexmk -pdf report.tex slides.tex
