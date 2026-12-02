"""Build lossless disk templates offline; never runs matching or retains its fields."""
from pathlib import Path
import sys
import json
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.phosphorosis_templates import load_catalog
from src.phosphorosis_shared_cv import SharedCVMatcher
from src.phosphorosis_template_cache import template_cache_key,load_or_prepare

engine=SharedCVMatcher(ROOT)
engine.localizer._configure_opencv_threads(engine.config)
started=time.perf_counter()
counts={}
for difficulty in ('difficulty','nightmare'):
    for index,floor in enumerate(load_catalog(ROOT,difficulty).floors):
        cfg=engine.config_for_template(floor)
        key=template_cache_key(floor,cfg,engine.template_implementation)
        prepared,status=load_or_prepare(floor,cfg,engine.templates,engine.template_cache_root,key)
        counts[status]=counts.get(status,0)+1
        del prepared
        if (index+1)%12==0:print(difficulty,index+1,counts,flush=True)
print(json.dumps(dict(counts=counts,elapsed_seconds=time.perf_counter()-started)),flush=True)
