"""Optional SDK contract checks, run after installing the project's dependencies."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('openenv'), 'Install project dependencies for SDK contract tests')
class EnvironmentTests(unittest.TestCase):
    def test_installed_package_exports_implemented_schemas(self):
        import notification_optimizer
        self.assertEqual(notification_optimizer.NotificationAction.__name__, 'NotificationAction')
        self.assertEqual(notification_optimizer.NotificationObservation.__name__, 'NotificationObservation')

    def test_step_sets_openenv_reward_and_terminal_reward_is_zero(self):
        from notification_optimizer.server.my_environment import NotificationEnvironment
        from notification_optimizer.models import NotificationAction
        env = NotificationEnvironment()
        obs = env.reset(task='sommelier')
        self.assertEqual(obs.reward, 0)
        obs = env.step(NotificationAction(decision='send', notification_type='promo'))
        self.assertEqual(obs.reward, obs.last_reward)
        self.assertNotEqual(obs.reward, 0)  # each context has a nonzero promotional-send outcome
        for _ in range(30):
            obs = env.step(NotificationAction(decision='skip'))
        self.assertTrue(obs.done)
        self.assertEqual(obs.reward, 0)
        self.assertEqual(env.state().reward, 0)

    def test_http_wrapper_propagates_nonzero_reward(self):
        from fastapi.testclient import TestClient
        from notification_optimizer.server.app import app
        with TestClient(app) as client:
            reset = client.post('/reset', json={'options': {'task': 'sommelier'}})
            self.assertEqual(reset.status_code, 200)
            response = client.post('/step', json={'action': {'decision': 'send', 'notification_type': 'promo'}})
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(result['reward'], result['observation']['last_reward'])
            self.assertNotEqual(result['reward'], 0)

    def test_source_tree_entry_point_remains_importable(self):
        from server.my_environment import NotificationEnvironment
        self.assertEqual(NotificationEnvironment().reset(task='firefighter').reward, 0)
