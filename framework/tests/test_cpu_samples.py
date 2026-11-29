# SPDX-License-Identifier: MIT
import tempfile
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET
from dbtp.cpu_samples import import_run


class SampleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.counts = {'modules':[{'id':'main','uuid':'abc'}], 'hot_blocks':[
            {'module':'main','offset':16,'instructions':[{'encoding':'abcd','offset':16}]}]}
        self.raw = self.create('samples.xml','time-sample',['thread','time','cp-user-callstack','sample-type','thread-state'])
        self.profile = self.create('profile.xml','time-profile',['thread','time','stack','weight','thread-state'])

    def create(self, filename, schema, names):
        root = ET.Element('trace-query-result')
        node = ET.SubElement(root,'node',xpath='/run[1]/data/table[1]')
        cols = ET.SubElement(node,'schema',name=schema)
        for name in names:
            ET.SubElement(ET.SubElement(cols,'col'),'mnemonic').text = name
        return root

    def add(self, doc, time, weight=7, uuid='ABC', blocked=False):
        row = ET.SubElement(doc.find('node'),'row')
        row.append(ET.fromstring('<thread><tid>8</tid><process><pid>3</pid></process></thread>'))
        ET.SubElement(row,'time').text = str(time)
        if doc is self.raw:
            ET.SubElement(ET.SubElement(row,'stack'),'text-address').text = '4112'
            ET.SubElement(row,'kind',fmt='Timer Fired')
        else:
            frame = ET.SubElement(ET.SubElement(row,'stack'),'frame',addr='0x1011')
            ET.SubElement(frame,'binary',{'UUID':uuid,'load-addr':'0x1000'})
            ET.SubElement(row,'weight').text = str(weight)
        ET.SubElement(row,'state').text = 'Blocked' if blocked else 'Running'

    def load(self):
        for doc, name in [(self.raw,'samples.xml'),(self.profile,'profile.xml')]:
            ET.ElementTree(doc).write(self.root/name)
        return import_run(self.root,self.counts)

    def test_adjusted_pc_weight_unknown_and_blocked(self):
        self.add(self.raw,1)
        self.add(self.raw,2)
        self.add(self.raw,3,blocked=True)
        self.add(self.profile,1)
        self.add(self.profile,2,weight=13,uuid='DEF')
        result = self.load()
        self.assertEqual([('main+10+abcd',7),(None,13)],[(r['block'],r['weight_ns']) for r in result['rows']])
        self.assertEqual(sum(result['excluded'].values()),1)

    def test_overlap(self):
        self.counts['hot_blocks'].append(dict(self.counts['hot_blocks'][0],offset=12))
        self.add(self.raw,1)
        self.add(self.profile,1)
        self.assertEqual(self.load()['rows'][0]['reason'],'overlapping blocks')

    def test_missing_weight(self):
        self.add(self.raw,1)
        with self.assertRaisesRegex(ValueError,'missing weights'):
            self.load()

    def test_duplicate(self):
        self.add(self.raw,1)
        self.add(self.raw,1)
        with self.assertRaisesRegex(ValueError,'duplicate raw'):
            self.load()
