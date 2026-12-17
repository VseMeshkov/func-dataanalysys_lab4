"""Verify that simulated observations satisfy the stated differential equations."""

import unittest

import numpy as np

from src.differential import EQUATIONS, GENERATORS, as_table
from src.expressions import reference_graph
from src.numerics import fit, predict


class DifferentialTests(unittest.TestCase):
    def test_each_experiment_satisfies_its_equation_before_and_after_intervention(self):
        for equation in EQUATIONS:
            weights = np.array([np.mean(bounds) for bounds in equation.bounds])
            graph = reference_graph(
                equation.inputs, equation.parameters, (equation.formula,)
            )
            for changed in (False, True):
                with self.subTest(equation=equation.name, changed=changed):
                    generator = GENERATORS[equation.group]
                    values = generator(
                        equation, weights, np.random.default_rng(13), 128, changed
                    )
                    x, y = as_table(values, equation.inputs)
                    np.testing.assert_allclose(
                        predict(graph, x, weights), y, atol=1e-10
                    )
                    if not changed:
                        fitted, _, _ = fit(graph, x, y)
                        np.testing.assert_allclose(fitted, weights, atol=1e-10)

    def test_forcing_intervention_changes_the_solution_and_removes_the_force(self):
        equation = next(eq for eq in EQUATIONS if eq.name == "forced")
        generator = GENERATORS[equation.group]
        original = generator(
            equation, (1.0, 0.25, 1.0), np.random.default_rng(5), 128, False
        )
        changed = generator(
            equation, (1.0, 0.25, 1.0), np.random.default_rng(5), 128, True
        )
        np.testing.assert_array_equal(changed[:, 2], 0.0)
        self.assertGreater(np.linalg.norm(original[:, 0] - changed[:, 0]), 1.0)

    def test_wave_uses_independent_spatial_terms(self):
        equation = next(eq for eq in EQUATIONS if eq.name == "wave")
        values = GENERATORS["wave"](
            equation, (1.0,), np.random.default_rng(4), 128, False
        )
        self.assertEqual(np.linalg.matrix_rank(values[:, :3]), 3)
