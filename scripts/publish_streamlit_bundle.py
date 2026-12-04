"""Download the verified latest Phase 2F bundle into the Streamlit app artifacts."""
from pathlib import Path
import json
from dashboard.bundle_utils import download_latest_bundle,validate_bundle

ROOT=Path(__file__).resolve().parents[1]
def main():
 artifacts=ROOT/"artifacts"
 artifacts.mkdir(parents=True,exist_ok=True)
 bundle,report=download_latest_bundle(artifacts)
 print("STREAMLIT_BUNDLE_VALIDATED",json.dumps(validate_bundle(bundle,report),sort_keys=True))
if __name__=="__main__": main()
