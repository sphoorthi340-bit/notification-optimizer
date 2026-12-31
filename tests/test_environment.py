import importlib.util
import unittest


_OPENENV_AVAILABLE = importlib.util.find_spec('openenv') is not None
_SKIP_REASON = 'Install project dependencies for SDK contract tests'


@unittest.skipUnless(_OPENENV_AVAILABLE, _SKIP_REASON)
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


@unittest.skipUnless(_OPENENV_AVAILABLE, _SKIP_REASON)
class EnvironmentEdgeCaseTests(unittest.TestCase):
    """Additional checks for neglected task routing, terminal states, HTTP parity, and grading."""

    def setUp(self):
        from notification_optimizer.server.my_environment import NotificationEnvironment
        self.env = NotificationEnvironment()
        self.env.reset(task='sommelier')

    def test_all_five_tasks_reset_and_accept_step(self):
        from notification_optimizer.models import NotificationAction

        tasks = ('archivist', 'scheduler', 'negotiator', 'firefighter', 'sommelier')
        for task in tasks:
            with self.subTest(task=task):
                obs = self.env.reset(task=task)
                self.assertFalse(obs.done)
                self.assertEqual(obs.reward, 0)

                step_obs = self.env.step(NotificationAction(decision='skip'))
                self.assertEqual(step_obs.reward, step_obs.last_reward)
                self.assertIsInstance(step_obs.done, bool)

    def test_invalid_task_name_raises_error(self):
        with self.assertRaises((ValueError, KeyError)):
            self.env.reset(task='nonexistent_task_xyz')

    def test_reset_after_terminal_episode_clears_done_and_restores_zero_reward(self):
        from notification_optimizer.models import NotificationAction

        self.env.reset(task='sommelier')
        obs = None
        for _ in range(40):
            obs = self.env.step(NotificationAction(decision='skip'))
            if obs.done:
                break
        self.assertIsNotNone(obs)
        self.assertTrue(obs.done)

        restarted = self.env.reset(task='sommelier')
        self.assertFalse(restarted.done)
        self.assertEqual(restarted.reward, 0)
        self.assertEqual(self.env.state().reward, 0)

    def test_negotiator_repeated_promos_can_reach_terminal_opt_out(self):
        from notification_optimizer.models import NotificationAction

        obs = self.env.reset(task='negotiator')
        self.assertEqual(obs.reward, 0)

        reached_done = False
        for _ in range(50):
            obs = self.env.step(NotificationAction(decision='send', notification_type='promo'))
            self.assertEqual(obs.reward, obs.last_reward)
            if obs.done:
                reached_done = True
                break

        self.assertTrue(reached_done, 'Expected repeated promos in negotiator to trigger terminal opt-out')
        after_terminal = self.env.step(NotificationAction(decision='skip'))
        self.assertTrue(after_terminal.done)
        self.assertEqual(after_terminal.reward, 0)
        self.assertEqual(after_terminal.last_reward, 0)

    def test_sommelier_exposes_evaluated_and_current_context_fields(self):
        from notification_optimizer.models import NotificationAction

        reset_obs = self.env.reset(task='sommelier')
        self.assertTrue(hasattr(reset_obs, 'current_context'))

        step_obs = self.env.step(NotificationAction(decision='send', notification_type='promo'))
        self.assertTrue(
            hasattr(step_obs, 'evaluated_context'),
            'Sommelier step observation should expose evaluated_context',
        )
        self.assertIsNotNone(step_obs.evaluated_context)
        self.assertIsNotNone(step_obs.current_context)

    def test_singleton_state_shared_across_thin_environment_instances(self):
        from notification_optimizer.server.my_environment import NotificationEnvironment
        from notification_optimizer.models import NotificationAction

        env_a = NotificationEnvironment()
        env_b = NotificationEnvironment()

        env_a.reset(task='scheduler')
        env_a.step(NotificationAction(decision='skip'))
        state_from_b = env_b.state()
        self.assertEqual(state_from_b.reward, env_a.state().reward)

    def test_offline_grade_returns_numeric_score(self):
        from notification_optimizer.models import NotificationAction

        self.env.reset(task='firefighter')
        self.env.step(NotificationAction(decision='skip'))
        result = self.env.grade()
        self.assertIsInstance(result, dict)
        self.assertIn('score', result)
        self.assertIsInstance(result['score'], (int, float))

    def test_http_health_state_and_terminal_reward_parity(self):
        from fastapi.testclient import TestClient
        from notification_optimizer.server.app import app

        with TestClient(app) as client:
            health = client.get('/health')
            self.assertEqual(health.status_code, 200)

            reset = client.post('/reset', json={'options': {'task': 'sommelier'}})
            self.assertEqual(reset.status_code, 200)

            state_resp = client.get('/state')
            self.assertIn(state_resp.status_code, (200, 405))

            done = False
            last_payload = None
            for _ in range(45):
                resp = client.post('/step', json={'action': {'decision': 'skip'}})
                self.assertEqual(resp.status_code, 200)
                last_payload = resp.json()
                self.assertEqual(last_payload['reward'], last_payload['observation']['last_reward'])
                if last_payload['observation'].get('done'):
                    done = True
                    break

            self.assertTrue(done)
            self.assertEqual(last_payload['reward'], 0)

            # Repeated step after terminal should stay terminal with zero immediate reward
            extra = client.post('/step', json={'action': {'decision': 'skip'}})
            self.assertEqual(extra.status_code, 200)
            extra_payload = extra.json()
            self.assertTrue(extra_payload['observation'].get('done'))
            self.assertEqual(extra_payload['reward'], 0)

    def test_http_invalid_task_returns_client_or_server_error(self):
        from fastapi.testclient import TestClient
        from notification_optimizer.server.app import app

        with TestClient(app) as client:
            resp = client.post('/reset', json={'options': {'task': 'invalid_task_name'}})
            self.assertIn(resp.status_code, (400, 404, 422, 500))
