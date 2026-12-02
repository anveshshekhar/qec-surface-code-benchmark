#!/usr/bin/env bash
# Reproduce every number and figure in the report (about 15 minutes on 2 CPU cores).
set -e
pip install -r requirements.txt
python m1_0_stim_basics.py
python m1_1_stabilizer_verification.py
python m1_2_repetition_code_memory.py
python m1_3_custom_mwpm_decoder.py
python m1_4_1_5_surface_code_threshold.py
python m1_6_1_7_xzzx_biased_noise.py
python -m unittest discover -s tests -v
if command -v pdflatex >/dev/null 2>&1; then
  (cd report && python build_numbers.py ../results . && pdflatex -interaction=nonstopmode report.tex >/dev/null && pdflatex -interaction=nonstopmode report.tex >/dev/null && echo "report/report.pdf built")
fi
