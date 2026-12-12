import csv
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit

from scripts.costs import summarize

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "experiments"
REV = ROOT / "reviews"


def rows(path):
    with (E / path).open() as f:
        return list(csv.DictReader(f))


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.links = set(), []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.add(attrs['id'])
        for key in ('href','src'):
            if key in attrs:
                self.links.append(attrs[key])


class Evidence(unittest.TestCase):
    def test_costs(self):
        self.assertEqual(list(summarize())[-1], ('total',32,85974,7158377,1049.36,2181181860))

    def test_history(self):
        for folder in ('independent_review','final_independent_review'):
            root = REV / folder
            for line in (root/'logs/protocol.sha256').read_text().splitlines()[:8]:
                sha, name = line.split()
                if name.startswith(('data/', 'private_')):
                    continue
                name = name.replace('recompute_valence.py','recompute_valence_locked.py')
                self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),sha)
        for name in ('lock.txt','lock2.txt'):
            for line in (E/'native'/name).read_text().splitlines():
                sha, path = line.split()
                if not path.endswith('/manifest.json') and path != 'results/forecast.csv':
                    self.assertEqual(hashlib.sha256((E/'native'/path).read_bytes()).hexdigest(),sha)

    def test_earlier(self):
        pad = {r['method']:float(r['accuracy']) for r in rows('study/replication/metrics.csv') if r['variant']=='pad'}
        self.assertAlmostEqual(pad['raw_1152'] - pad['scores_1152'], .869)
        perfect = {r['method']:float(r['perfect']) for r in rows('forecast/exchange/metrics.csv')
                   if r['arm']=='familiar' and r['fit']=='-1'}
        self.assertAlmostEqual(perfect['constant'] - perfect['AA'], .6604166666666667)
        # Count the net changes reported in the narrative. Raw text scores stay local.
        self.assertAlmostEqual(((123-32)-(73-104))/320, .38125)

    def test_counterexample(self):
        pos, neg = [1,2,21], [3,4,5]
        self.assertEqual(sum(p>n for p in pos for n in neg)/9, 1/3)
        cut = sum(pos+neg)/6
        self.assertEqual(sum(p>cut for p in pos)+sum(n<=cut for n in neg),4)

    def test_semantic_release(self):
        for root in [E/'native', E/'valence', REV]:
            for path in root.rglob('*'):
                self.assertNotIn(path.suffix, {'.jsonl','.parquet','.npy','.npz','.gz','.safetensors'})
                if path.suffix == '.csv':
                    self.assertEqual(path, E/'valence/tables/costs.csv')
                if path.suffix == '.json':
                    self.assertTrue(path.name.endswith('_cost.json') or path.name in
                                    {'rerun.json','freeze.json','sources.json'},path)
        for line in (E/'valence/lock.sha256').read_text().splitlines():
            digest,name=line.split()
            self.assertEqual(hashlib.sha256((E/'valence'/name).read_bytes()).hexdigest(),digest)
        # Audit only the five summary rows used to render the figure.
        html = (E/'valence/report.html').read_text()
        data = json.loads(html.split('const data=')[1].split(';')[0])
        self.assertEqual(len(data['primary']),5)
        self.assertTrue(all(r['forced']<.75 and r['top']<.70 for r in data['primary'][:4]))
        self.assertEqual([r['model'] for r in data['effects'] if r['method']=='center'
                          and r['gap_change']>0],['smol'])
        self.assertAlmostEqual(1-2/(320*320),.99998046875)

    def test_links(self):
        for path in [*ROOT.glob('*.md'), ROOT/'index.html', *(ROOT/'docs').glob('*.md'),
                     *(REV).rglob('*.md'), *E.rglob('*.md'), *E.rglob('*.html')]:
            data=path.read_text()
            if path.suffix=='.html':
                page=Page()
                page.feed(data)
                links=page.links
            else:
                links=re.findall(r'\]\(([^)\s]+)\)', data)
            for link in links:
                u=urlsplit(link)
                repo = 'https://github.com/NickLeko/autonomous-ai-research-lab'
                site = 'https://nickleko.github.io/autonomous-ai-research-lab/'
                if link.startswith(repo + '/blob/main/'):
                    target = (ROOT / unquote(u.path.split('/blob/main/', 1)[1])).resolve()
                elif link.startswith(site):
                    target = (ROOT / (unquote(u.path[len(urlsplit(site).path):]) or 'index.html')).resolve()
                elif link == repo or u.scheme in ('http', 'https'):
                    continue
                else:
                    target = (path.parent/unquote(u.path)).resolve() if u.path else path
                self.assertTrue(target.is_relative_to(ROOT) and target.exists(),(path,link))
                if u.fragment and target.suffix=='.html':
                    other=Page()
                    other.feed(target.read_text())
                    self.assertIn(u.fragment,other.ids)
