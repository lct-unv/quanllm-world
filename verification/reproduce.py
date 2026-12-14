from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
for folder in ['paper/figures','paper/submission_nc']:(root/folder).mkdir(parents=True,exist_ok=True)
for s in ['replay','scripts/carbon_density','scripts/normalized_verification','paper/figs/verification_transfer','paper/figs/main_comparisons','paper/figs/scale_cost','paper/figs/normalized_search']:
    subprocess.run([sys.executable,'-B',s+'.py'],cwd=root,check=True)
