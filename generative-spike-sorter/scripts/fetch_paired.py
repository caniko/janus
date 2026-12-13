"""Fetch only the bounded original SpikeForest paired NWB, not any sorter output."""
from hashlib import sha256
from pathlib import Path
import requests


URL = 'https://dandiarchive.s3.amazonaws.com/blobs/3e4/e44/3e4e4472-42b7-423d-961f-4b20b63cc178'
DIGEST = 'fc3cdd30632a8fb4011fd47cafb06e44b3c5fb726d1001fb358a20af0d85a8e1'
SIZE = 25411520
TARGET = Path('runs/english-cell2.nwb')


if __name__=='__main__':
    if TARGET.exists():
        raise FileExistsError(TARGET)
    with requests.Session() as session:
        session.trust_env = False
        with session.get(URL,stream=True,timeout=25,allow_redirects=False) as r:
            if r.status_code!=200 or int(r.headers['Content-Length'])!=SIZE:
                raise ValueError('unexpected public asset response')
            raw = r.raw.read(SIZE)
    if sha256(raw).hexdigest()!=DIGEST:
        raise ValueError('paired NWB digest mismatch')
    with TARGET.open('xb') as f:
        f.write(raw)
    print(DIGEST)
