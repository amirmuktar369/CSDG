
import unittest

import numpy as np
from csdg.feasibility_checker import FeasibilityChecker
from csdg import utils
from csdg import CSDG, ExtractDescriptions

class Test(unittest.TestCase):
    seed = 42
    rng: np.random.Generator = np.random.default_rng(seed=seed)
    fixtures = {
        "N": 100,
        "mean": 50,
        "std": 10,
        "bounds": [0,100],
        "modes": [[40, 4], [60, 6]],
        "random_state": seed
    }

    # --------------------- feasibility_checker tests -------------------------
    def test_feasibility_checker(self):
        data: dict = self.fixtures.copy()
        del data["random_state"]

        # The sanity check will return None if no conflict is found.
        self.assertEqual(FeasibilityChecker(**data).validate(), None)

    def test_feasibility_checker_when_size_is_invalid(self):
        data: dict = self.fixtures.copy()
        del data["random_state"]

        # Make data size small 
        data["N"] = 1

        with self.assertRaises(ValueError):
            FeasibilityChecker(**data).validate()

    def test_feasibility_checker_when_bounds_are_invalid(self):
        data: dict = self.fixtures.copy()
        del data["random_state"]

        # Bound limit interchanged; lower > upper
        data["bounds"] = [data["bounds"][1], data["bounds"][0]]

        with self.assertRaises(ValueError):
            FeasibilityChecker(**data).validate()

    def test_feasibility_checker_when_mean_is_invalid(self):
        data: dict = self.fixtures.copy()
        del data["random_state"]

        # mean is beyond bounds
        data["mean"] = 150

        with self.assertRaises(ValueError):
            FeasibilityChecker(**data).validate()

    def test_feasibility_checker_when_std_is_invalid(self):
        data: dict = self.fixtures.copy()
        del data["random_state"]

        # Negative std is not allowed
        data["std"] *= -1

        with self.assertRaises(ValueError):
            FeasibilityChecker(**data).validate()

    def test_feasibility_checker_when_mode_is_invalid(self):
        data: dict = self.fixtures.copy()
        del data["random_state"]

        # The freqs has surpassed the size of the data n

        # --- freq count case ---
        data["modes"] = [[40, 76], [60, 33]]
        with self.assertRaises(ValueError):
            FeasibilityChecker(**data).validate()

        # --- percentages case ---
        n: int = data["N"]
        data["modes"] = [[40, 76/n], [60, 33/n]]
        with self.assertRaises(ValueError):
            FeasibilityChecker(**data).validate()

    def test_feasibility_checker_when_mode_dominates_with_conflict(self):
        data: dict = self.fixtures.copy()
        del data["random_state"]

        # mu != mode
        # sigma != 0

        # --- freq count case ---
        data["modes"] = [[40, 100]]
        with self.assertRaises(ValueError):
            FeasibilityChecker(**data).validate()

        # --- percentages case ---
        data["modes"] = [[40, 1]]
        with self.assertRaises(ValueError):
            FeasibilityChecker(**data).validate()

    def test_feasibility_checker_when_mode_dominates(self):
        data: dict = self.fixtures.copy()
        del data["random_state"]

        # The checker will return an array of repeated values
        expected_return_arr = np.repeat([50], 100)

        # --- freq count case ---
        data.update({"modes": [[50,100]], "std": 0})
        self.assertTrue(np.array_equal(np.array(FeasibilityChecker(**data).validate()), 
                                       expected_return_arr))
        
        # --- percentages case ---
        data["modes"] = [[50,1]]
        self.assertTrue(np.array_equal(np.array(FeasibilityChecker(**data).validate()), 
                                       expected_return_arr))

    def test_feasibility_checker_when_mode_set_dominates_with_conflict(self):
        data: dict = self.fixtures.copy()
        del data["random_state"]

        # mu != sum(freqs*vals)/n   
        # sigma != sqrt(sum(freqs*(vals-self.mu)**2)/n)

        # --- freq count case ---
        data.update({"mean": 60, "std": 8, "modes": [[40, 50], [60, 50]]})
        with self.assertRaises(ValueError):
            FeasibilityChecker(**data).validate()

        # --- percentages case ---
        data["modes"] = [[40, 0.5], [60, 0.5]]
        with self.assertRaises(ValueError):
            FeasibilityChecker(**data).validate()

    def test_feasibility_checker_when_mode_set_dominates(self):
        data: dict = self.fixtures.copy()
        del data["random_state"]

        # --- freq count case ---
        data["modes"] = [[40, 50], [60, 50]]
        self.assertTrue(np.array_equal(np.array(FeasibilityChecker(**data).validate()), 
                                       np.repeat([40,60], 50)))
        
        # --- percentages case ---
        data["modes"] = [[40, 0.5], [60, 0.5]]
        self.assertTrue(np.array_equal(np.array(FeasibilityChecker(**data).validate()), 
                                       np.repeat([40,60], 50)))

    def test_feasibility_checker_when_std_equal_0(self):
        data: dict = self.fixtures.copy()
        del data["random_state"]

        # If sigma is 0, then mode = mean
        data.update({"std": 0, "modes": []})

        self.assertTrue(np.array_equal(np.array(FeasibilityChecker(**data).validate()), 
                                        np.repeat([50], 100)))

    # -------------------------------------------------------------------------

    # ---------------------------- utils tests --------------------------------
    def test_anchoring_values_to_X(self):
        data = self.fixtures
        X: np.ndarray = np.zeros(data["N"])
        m: int = data["N"] - 2
        modes: np.ndarray = np.array(data["modes"])
        bounds: np.ndarray = np.array(data["bounds"])

        anchored_X, anchor_indices = utils.anchor_to_X(X, m, modes, bounds, self.rng)

        # Check if the mode values are correctly anchored
        # 40 repeated 4 times, 60 repeated 6 times, then the bounds and the remaing space for 0s
        self.assertTrue(np.array_equal(
            np.sort(anchored_X), np.repeat([0,40,60,100],[89,4,6,1])
        ))

        # Check if the size of the anchor indices matches the amounts of anchored elements
        # 10 modes and 2 bounds = 12
        self.assertEqual(anchor_indices.size, 12)

    def test_get_q_target_and_tol_values(self):
        m: int = self.fixtures["N"]
        a: float = 3

        q_target, q_tol = utils.get_q_target_and_tol(m, a)

        self.assertAlmostEqual(q_target, 93.25)
        self.assertAlmostEqual(q_tol, 4.5)

    def test_get_q_target_and_tol_when_zero_a(self):
        m: int = self.fixtures["N"]
        a: float = 0

        q_target, q_tol = utils.get_q_target_and_tol(m, a)

        self.assertAlmostEqual(q_target, 100)
        self.assertAlmostEqual(q_tol, 0)

    def test_violated_bounds(self):
        bounds: np.ndarray = self.fixtures["bounds"]
        vals: tuple[float,...] = (5, 115)

        self.assertTrue(utils.bounds_violated(bounds, vals))

    def test_not_violated_bounds(self):
        bounds: np.ndarray = self.fixtures["bounds"]
        vals: tuple[float,...] = (13, 70)

        self.assertFalse(utils.bounds_violated(bounds, vals))

    def test_violated_bounds_when_values_are_equal_to_bounds(self):
        bounds: np.ndarray = self.fixtures["bounds"]
        vals: tuple[float,...] = (0,100)

        self.assertFalse(utils.bounds_violated(bounds, vals))

    def test_delta_q_result(self):
        x_i: float = 5
        x_j: float = 3
        delta: float = 2

        self.assertEqual(utils.delta_q(x_i, x_j, delta), 16)

    def test_delta_q_when_delta_is_zero(self):
        x_i: float = 5
        x_j: float = 3
        delta: float = 0

        self.assertEqual(utils.delta_q(x_i, x_j, delta), 0)

    def test_delta_q_when_delta_is_negative(self):
        x_i: float = 5
        x_j: float = 3
        delta: float = -2

        self.assertEqual(utils.delta_q(x_i, x_j, delta), 0)

    def test_delta_q_when_values_are_equal(self):
        x_i: float = 5
        x_j: float = 5
        delta: float = 2

        self.assertEqual(utils.delta_q(x_i, x_j, delta), 8)

    def test_delta_q_when_values_are_zero(self):
        x_i: float = 0
        x_j: float = 0
        delta: float = 2

        self.assertEqual(utils.delta_q(x_i, x_j, delta), 8)

    def test_delta_q_when_values_are_negative(self):
        x_i: float = -5
        x_j: float = -3
        delta: float = 2

        self.assertEqual(utils.delta_q(x_i, x_j, delta), 0)

    def test_delta_q_when_values_and_delta_are_negative(self):
        x_i: float = -5
        x_j: float = -3
        delta: float = -2

        self.assertEqual(utils.delta_q(x_i, x_j, delta), 16)

    def test_solution_results(self):
        m: float = 100
        p: float = 1.5
        q: float = 95

        x, y = utils.solution(m, p, q)

        self.assertAlmostEqual(x, 0.4489578808281798)
        self.assertAlmostEqual(y, -1.9489578808281798)

    def test_solution_when_p_is_zero(self):
        m: float = 100
        p: float = 0
        q: float = 95

        x, y = utils.solution(m, p, q)

        self.assertAlmostEqual(x, np.sqrt(2))
        self.assertAlmostEqual(y, -np.sqrt(2))

    def test_solution_when_q_is_zero(self):
        m: float = 100
        p: float = 1.5
        q: float = 0

        x, y = utils.solution(m, p, q)

        self.assertAlmostEqual(x, 6.245534289816611)
        self.assertAlmostEqual(y, -7.745534289816611)

    def test_solution_when_p_and_q_are_zero(self):
        m: float = 100
        p: float = 0
        q: float = 0

        x, y = utils.solution(m, p, q)

        self.assertAlmostEqual(x, np.sqrt(2*99)/2)
        self.assertAlmostEqual(y, -np.sqrt(2*99)/2)

    def test_solution_where_result_is_complex(self):
        m: float = 100
        p: float = 1.5
        q: float = 98

        with self.assertRaises(ValueError):
            utils.solution(m, p, q)

    def test_moments_with_single_degree(self):
        X: np.ndarray = np.array([1, 2, 3])
        degree: int = 2

        self.assertEqual(utils.moments(X, degree), (14,))

    def test_moments_with_multiple_degrees(self):
        X: np.ndarray = np.array([1, 2, 3])
        degree: tuple[int,...] = (1, 2)

        self.assertEqual(utils.moments(X, degree), (6, 14))

    def test_jump_possibility_is_true(self):
        a: float = 3
        error: float = 4
        diff: float = 0.5

        self.assertTrue(utils.jump_possible(a, error, diff))

    def test_jump_possibility_is_false(self):
        a: float = 3
        error: float = 1
        diff: float = 0.5

        self.assertFalse(utils.jump_possible(a, error, diff))

    def test_jump_delta_possible(self):
        error: float = 4
        diff: float = 0.5
        defined_delta: float = 2

        is_possible, delta = utils.jump_delta(error, diff, defined_delta)

        self.assertTrue(is_possible)
        self.assertNotEqual(delta, defined_delta)

    def test_jump_delta_not_possible(self):
        error: float = -2
        diff: float = 0.5
        defined_delta: float = 2

        is_possible, delta = utils.jump_delta(error, diff, defined_delta)

        self.assertFalse(is_possible)
        self.assertEqual(delta, defined_delta)

    # -------------------------------------------------------------------------

    # ---------------------------- Output tests -------------------------------
    def test_reconstruction_outcome(self):
        args = self.fixtures.copy()
        # No modal awareness
        del args["modes"]

        generator = CSDG(**args)
        synth_data = generator.dataset()

        self.assertEqual(args["N"], synth_data.size)
        self.assertAlmostEqual(args["mean"], synth_data.mean(), delta=args["mean"]*0.01)
        self.assertAlmostEqual(args["std"], synth_data.std(), delta=args["std"]*0.02)
        self.assertEqual(args["bounds"][0], synth_data.min())
        self.assertEqual(args["bounds"][1], synth_data.max())

    def test_reconstruction_outcome_mode_awareness(self):
        args = self.fixtures.copy()
        args["modes"] = {val:freq for val,freq in args["modes"]}

        generator = CSDG(**args)
        synth_data = generator.dataset()
        modes_synth = ExtractDescriptions(synth_data).mode()

        modes_synth = [(val, freq) for val, freq in modes_synth.items()]
        modes_real = [(val, freq) for val, freq in args["modes"].items()]

        self.assertEqual(args["N"], synth_data.size)
        self.assertAlmostEqual(args["mean"], synth_data.mean(), delta=args["mean"]*0.01)
        self.assertAlmostEqual(args["std"], synth_data.std(), delta=args["std"]*0.02)
        self.assertEqual(args["bounds"][0], synth_data.min())
        self.assertEqual(args["bounds"][1], synth_data.max())
        self.assertTrue(np.array_equal(modes_real, modes_synth))

    def test_failed_reconstruction_outcome_due_to_infeasibility(self):
        args = self.fixtures.copy()
        del args["modes"]
        args["N"] = 1

        with self.assertRaises(ValueError):
            generator = CSDG(**args)
            synth_data = generator.dataset()

    def test_failed_reconstruction_outcome_due_to_inability_to_converge(self):
        args = self.fixtures.copy()
        del args["modes"]

        args["std"] = 45

        with self.assertRaises(ValueError):
            generator = CSDG(**args)
            synth_data = generator.dataset()

    def test_failed_reconstruction_outcome_due_to_higher_mode_to_freevalue_ratio(self):
        args = self.fixtures.copy()
        args["modes"] = {40: 23, 60: 41}

        with self.assertRaises(ValueError):
            generator = CSDG(**args)
            synth_data = generator.dataset()

    def test_failed_reconstruction_outcome_due_to_early_termination(self):
        args = self.fixtures.copy()
        del args["modes"]
        args["max_iter"] = 1

        with self.assertRaises(ValueError):
            generator = CSDG(**args)
            synth_data = generator.dataset()

    # -------------------------------------------------------------------------

    
if __name__ == '__main__':
    unittest.main()