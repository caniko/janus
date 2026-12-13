"""Synthetic NCS: seeded independent noise, repeated pulse pairs and a gap. Temporary files only."""
from importlib.util import find_spec
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import numpy as np


def session_files(folder):
    n = 49152
    rng = np.random.default_rng(51569)
    y = rng.normal(size=(2,n,4))
    for block in y:
        for t in range(150,n-500,360):
            for k,at in enumerate([t,t+150]):
                x = np.arange(-12,13)-rng.uniform(-.45,.45)
                block[at-12:at+13,k] -= rng.uniform(19.,33.)*np.exp(-.5*(x/1.5)**2)
    paths = []
    for k in range(4):
        path = folder/f'{k}.ncs'
        paths.append(path)
        with path.open('xb') as f:
            header = f'-ADBitVolts 0.0000001\r\n-ADChannel {k}\r\n-InputInverted False\r\n'
            f.write(header.encode().ljust(16384,b'\0'))
            for i,block in enumerate(y):
                for a in range(0,n,512):
                    f.write(struct.pack('<QIII',1000000+3000000*i+50*a,k,20000,512))
                    f.write(np.rint(block[a:a+512,k]*10).astype('<i2').tobytes())
    return paths


def execute():
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        cmd = [sys.executable,'scripts/sort_ncs.py','--ncs',*session_files(folder),'--group','tet','--clock','adc',
               '--output',folder/'sort','--core','8192']
        proc = subprocess.run(cmd,capture_output=True,text=True,timeout=60)
        if proc.returncode:
            raise RuntimeError(proc.stderr+proc.stdout)
        repeated = subprocess.check_output(cmd+['--resume'],text=True,timeout=60)
        assert repeated==proc.stdout
        result = json.loads(repeated)
        assert len(result['segments'])==2 and all(r['events']>0 and r['processed_frames']==49152 for r in result['segments'])
        return result


@unittest.skipUnless(find_spec('torch') and find_spec('isosplit5'),'requires native research extras')
class Application(unittest.TestCase):
    def test_complete_session(self):
        result = execute()
        self.assertEqual(result['segments'][1]['clock']['origin_s'],4.)
        self.assertEqual(result['status'],'complete')


if __name__=='__main__':
    print(json.dumps(execute(),sort_keys=True,allow_nan=False))
