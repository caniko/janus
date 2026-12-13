from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from gensort.contracts import Clock,Block,Unit,Event
from gensort.phy import export_phy,import_phy


def fixture(path,seed=6259):
    clock = Clock('local','amp',4096,2.,20000.)
    channels = ('a','b','c','d')
    y = np.random.default_rng(seed).normal(size=(4096,4))
    block = Block(clock,0,channels,('g',)*4,y,np.ones_like(y,bool),(1.,)*4,(0.,)*4)
    bank,events = {},[]
    for i in range(2):
        u = Unit(unit_id=str(i),template_version='bank1',baseline_amplitude_uv=20.,reference_grid_id='physical',
                 baseline_status='declared_reference',calibration_record_id='cal',support_channel_ids=channels,group_ids=('g',))
        c = np.zeros((41,4))
        c[20,i] = -np.sqrt(2.)
        bank[u.key] = u,c
        for j in range(8):
            t = 150+j*400+(0 if j==0 else i*100)
            offset = -.3 if i==0 else .2
            y[t,i] -= 20.
            events.append(Event(event_id=f'{i}:{j}',unit_id=str(i),template_version='bank1',segment_id='local',clock_id='amp',
                                sample_index=t,fractional_offset=offset,time_seconds=clock.seconds(t,offset),amplitude_rel=1.,status='assigned'))
    return export_phy(path,block,bank,events,[dict(event_id='1:0',kind='unassigned_unit')],np.array([[0,0],[0,20],[0,40],[0,60]]))


def roundtrip():
    import sorrel
    from importlib.metadata import version
    assert version('sorrel-ephys')=='0.5.1'
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)/'phy'
        digest = fixture(path)
        s = sorrel.Session.open(path)
        s.set_label(0,'good')
        labels = import_phy(path,digest,sealed=False,document=s.curation())
        assert labels['history']['manual_labels']
        s.merge([1],0)
        merged = import_phy(path,digest,sealed=False,document=s.curation())
        assert merged['units']['0']['count']==16
        child = s.split(0,[1,4,6,9,10])
        split = import_phy(path,digest,sealed=False,document=s.curation())
        assert len(split['units'])==2
        s.split(child,[0,3])
        standalone = import_phy(path,digest,sealed=False,document=s.curation())
        s.save()
        sealed = import_phy(path,digest,sealed=True,document=sorrel.read_curation(path))
        def partition(r):
            return sorted(sorted(x['event_id'] for x in r['assignments'] if x['cluster']==int(k)) for k in r['units'])
        assert partition(standalone)==partition(sealed) and len(standalone['units'])==3
        assert sealed['empty_unit_ids']==[1]
        assert sealed['native']['alternatives']==[dict(event_id='1:0',kind='unassigned_unit')]
        e,f = sealed['native']['events'][:2]
        assert e['sample_index']==f['sample_index'] and e['time_seconds']<f['time_seconds']
        try:
            import_phy(path,digest,sealed=True,document=standalone['history'])
        except ValueError as exc:
            assert 'sealed' in str(exc)
        else:
            raise AssertionError('history applied twice')
        fresh = Path(root)/'fresh'
        fresh_hash = fixture(fresh,9463)
        other = sorrel.Session.open(fresh)
        other.split(1,[0,3,7])
        before = import_phy(fresh,fresh_hash,sealed=False,document=other.curation())
        other.save()
        after = import_phy(fresh,fresh_hash,sealed=True,document=sorrel.read_curation(fresh))
        assert partition(before)==partition(after) and ['1:0','1:3','1:7'] in partition(after)
        return dict(version=version('sorrel-ephys'),document=standalone['history'],sealed=sealed['history'],
                    labels=labels['history'],partition=partition(sealed),source=digest,split_only=partition(after),
                    event_sha256=sha256(json.dumps(sealed['native']['events'],sort_keys=True).encode()).hexdigest())


@unittest.skipUnless(find_spec('spikeinterface'),'requires SpikeInterface')
class Phy(unittest.TestCase):
    @unittest.skipUnless(find_spec('sorrel'),'requires isolated sorrel-ephys wheel')
    def test_sorrel(self):
        self.assertEqual(len(roundtrip()['partition']),3)

    def test_unrepresentable_and_stale(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'phy'
            digest = fixture(path)
            for k in ('notes','sorrel_unrepresentable'):
                with self.assertRaisesRegex(ValueError,'unsupported'):
                    import_phy(path,digest,sealed=False,document={'format_version':'2','unit_ids':[0,1],k:['edit']})
            with (path/'native.json').open('a') as f:
                f.write(' ')
            with self.assertRaisesRegex(ValueError,'source rows'):
                import_phy(path,digest,sealed=True,document={})


if __name__=='__main__':
    print(json.dumps(roundtrip(),sort_keys=True,allow_nan=False))
