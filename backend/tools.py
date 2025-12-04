import json, os, logging, datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
PATIENT_DIR = BASE / 'data' / 'patients'
LOG_FILE = BASE / 'logs' / 'interactions.log'
os.makedirs(LOG_FILE.parent, exist_ok=True)
logging.basicConfig(filename=str(LOG_FILE), level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

def log(info: str):
    print(info)
    logging.info(info)

def get_patient_by_name(name: str):
    # simple exact or case-insensitive match
    name = name.strip().lower()
    matches = []
    for p in PATIENT_DIR.glob('patient_*.json'):
        try:
            data = json.loads(p.read_text())
            if data.get('patient_name','').strip().lower() == name:
                matches.append(data)
        except Exception as e:
            log(f'Error reading {p}: {e}')
    if len(matches) == 0:
        log(f'Patient lookup: no match for "{name}"')
        return {'error':'not_found'}
    if len(matches) > 1:
        log(f'Patient lookup: multiple matches for "{name}"')
        return {'error':'multiple', 'matches':[m['patient_id'] for m in matches]}
    log(f'Patient lookup: found {matches[0]["patient_name"]} (id={matches[0]["patient_id"]})')
    return matches[0]
