# NMRFastProc as a TopSpin command. Runs every step (Fourier transform, phase,
# reference, baseline, quality check) on the study folder of the open dataset,
# shows the report in a window and reloads the dataset.
#
# Install: copy this file to <TopSpin>/exp/stan/nmr/py/user and type nmrpipeline.
# Set PYTHON to a Python 3 with the requirements installed, and PROJECT to the
# folder holding the nmrpipeline package. Settings saved from the window as
# nmrpipeline.json in the study folder are used; otherwise the defaults.
# TopSpin runs Jython 2.7, so this file avoids f-strings.

import os
import subprocess

PYTHON = r"C:\path\to\python.exe"           # e.g. NMRFastProc\python\python.exe
PROJECT = r"C:\path\to\NMRFastProc"          # the folder holding nmrpipeline/

cur = CURDATA()
if cur is None:
    ERRMSG("Open a dataset first.")
    EXIT()
folder = os.path.join(cur[3], cur[0])
SHOW_STATUS("nmrpipeline: processing " + folder)
env = dict(os.environ)
env["PYTHONPATH"] = PROJECT
quiet = open(os.devnull, "w")
p = subprocess.Popen([PYTHON, "-m", "nmrpipeline", "--run", folder, "--procno", cur[2]],
                     stdout=subprocess.PIPE, stderr=quiet, env=env)
report = p.communicate()[0]
quiet.close()
RE(cur)
VIEWTEXT("nmrpipeline", "nmrpipeline on " + folder, report, 0)   # 0: not modal
