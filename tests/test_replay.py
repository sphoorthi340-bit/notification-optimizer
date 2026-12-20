import json
import unittest
from pathlib import Path
from server.export_replay import export

class ReplayTests(unittest.TestCase):
    def test_exact_fixture_and_rewards(self):
        generated=export();saved=json.loads(Path('docs/lab/replay.json').read_text())
        generated.pop('source_base');saved.pop('source_base');self.assertEqual(generated,saved)
        for task,fixture in saved['tasks'].items():
            nodes=fixture['nodes']
            for n in nodes:
                for c in n['choices']:
                    self.assertAlmostEqual(nodes[c['next']]['total'],n['total']+c['reward'])
                    if task=='scheduler':
                        expected=.1 if c['action']['decision']=='skip' else {'peak':1.5,'active':.5,'avoid':-1}[n['observation']['window_quality']]
                        self.assertEqual(c['reward'],expected)
        self.assertTrue(any(n['terminal'] and n['observation'].get('opted_out') for n in saved['tasks']['negotiator']['nodes']))
        first=saved['tasks']['negotiator']['nodes'][0]['choices'][0]
        self.assertAlmostEqual(first['reward'],.45)
