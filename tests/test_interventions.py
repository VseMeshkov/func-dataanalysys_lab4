"""Paired physical simulations and validation-only candidate selection."""

import unittest

import numpy as np

from src import differential as base, more_graphs as more, research_data as extra
from src.expressions import reference_graph
from src.intervention_study import designs, decide
from src.numerics import predict
from src.research_methods import available
from src.selection import objective


class InterventionTests(unittest.TestCase):
    def test_all_equations_preserve_the_law(self):
        for eq in more.COLLECTION:
            with self.subTest(eq=eq.name):
                if eq in base.EQUATIONS:
                    simulate = base.GENERATORS[eq.group]
                elif eq in extra.EXTRA + extra.HELD_OUT:
                    simulate = extra.generate
                else:
                    simulate = more.simulate
                params = tuple((a + b) / 2 for a, b in eq.bounds)
                graph = reference_graph(eq.inputs, eq.parameters, (eq.formula,))
                raw = simulate(eq, params, np.random.default_rng(67), 128, False)
                second = simulate(
                    eq, params, np.random.default_rng(67), 128, False, alternative=True
                )
                self.assertFalse(np.allclose(raw[:, -1], second[:, -1]))
                x, y = base.as_table(second, eq.inputs)
                np.testing.assert_allclose(
                    predict(graph, x, np.array(params)), y, atol=1e-9
                )

    def test_equal_validation_budget(self):
        t = np.arange(128)
        perm = np.random.default_rng(127).permutation(128)
        plans = designs((t, t), (t, t), perm)
        self.assertEqual(
            [sum(len(x) for x, y in p) for p in plans.values()], [0, 128, 128, 128, 256]
        )
        np.testing.assert_array_equal(
            np.sort(np.concatenate([x for x, _ in plans["mixed"]])), t
        )

    def test_shared_fit_mean_and_no_replacement(self):
        eq = next(e for e in base.EQUATIONS if e.name == "transport")
        true = reference_graph(eq.inputs, eq.parameters, (eq.formula,))
        wrong = reference_graph(eq.inputs, eq.parameters, ("nu*u_xx",))

        def generate(seed, **kwargs):
            return base.as_table(
                base.modal_heat(
                    eq, (0.08, 0.6), np.random.default_rng(seed), 128, **kwargs
                ),
                eq.inputs,
            )

        a = generate(3, changed=True)
        b = generate(3, changed=False, alternative=True)
        case = available(
            dict(
                inputs=eq.inputs,
                outputs=(eq.output,),
                group=eq.group,
                parameter_names=eq.parameters,
                splits=dict(
                    train=generate(2, changed=False),
                    validation=generate(3, changed=False),
                ),
                interventions=dict(validation=a),
            )
        )
        ja = objective(wrong, case)["J"]
        jb = objective(wrong, case, experiments=(b,))["J"]
        self.assertAlmostEqual(
            objective(wrong, case, experiments=(a, b))["J"], (ja + jb) / 2
        )
        self.assertAlmostEqual(objective(wrong, case, experiments=(a, a))["J"], ja)
        self.assertGreater(abs(ja - jb), 1e-7)
        self.assertEqual(
            set(decide([wrong, true], case, b, np.arange(128)).values()), {true}
        )
        self.assertEqual(set(decide([], case, b, np.arange(128)).values()), {None})
