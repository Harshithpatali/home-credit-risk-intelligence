"""Download the verified latest Phase 6 application-only bundle into Streamlit artifacts."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from dashboard.bundle_utils import download_latest_bundle,validate_bundle

def main():
    artifacts=ROOT/"artifacts"
    artifacts.mkdir(parents=True,exist_ok=True)
    bundle,report=download_latest_bundle(artifacts)
    print("STREAMLIT_BUNDLE_VALIDATED",json.dumps(validate_bundle(bundle,report),sort_keys=True))

if __name__=="__main__":
    main()
