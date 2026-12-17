import unittest
from server.grader import grade_negotiator, grade_sommelier
from server.simulator import FirefighterSimulator, SommelierSimulator


class GradingTests(unittest.TestCase):
    def test_zero_score_optout_is_terminal_failure(self):
        result = grade_negotiator([{'obs_after': {'opted_out': True, 'user_score': 0.0, 'business_score': 1.0}}], 0, 1, 25)
        self.assertEqual(result['score'], 0)
        self.assertEqual(result['breakdown']['reason'], 'OPT_OUT')

    def test_missing_score_is_not_assumed_zero(self):
        result = grade_negotiator([{'obs_after': {'opted_out': True, 'user_score': None}}], 0.5, 1, 25)
        self.assertNotEqual(result.get('breakdown', {}).get('reason'), 'OPT_OUT')

    def test_sommelier_grades_action_context_before_transition(self):
        simulator = SommelierSimulator()
        simulator.contexts = ['watching_movie', 'gym']
        history = []
        for _ in range(3):
            action = {'decision': 'skip'}
            observation, reward, done = simulator.step(action)
            history.append({'action': action, 'obs_after': observation, 'reward': reward})
        self.assertEqual(simulator.current_idx, 1)
        self.assertEqual(history[-1]['obs_after']['evaluated_context'], 'watching_movie')
        self.assertEqual(grade_sommelier(history, 4.5, 3, 25)['score'], 1)

    def test_queue_ids_unique(self):
        simulator = FirefighterSimulator()
        for _ in range(200):
            queue = simulator._generate_queue()
            self.assertEqual(len({item['id'] for item in queue}), len(queue))

    def test_duplicate_discards_cannot_multiply_reward(self):
        def execute(discards):
            simulator = FirefighterSimulator()
            simulator.current_queue = [{'id': 'critical', 'urgency': 1, 'age_mins': 0}, {'id': 'old', 'urgency': 4, 'age_mins': 120}]
            return simulator.step({'send_now_id': 'critical', 'discard_ids': discards})[1]
        self.assertEqual(execute(['old']), execute(['old', 'old', 'old']))


if __name__ == '__main__':
    unittest.main()
