"""Standalone unit tests for utils/history.carry_list_name — run: python -m unittest tests.test_list_carry
Loads the module by path so no Home Assistant install is needed."""
import importlib.util, pathlib, unittest

_p = pathlib.Path(__file__).resolve().parents[1] / "custom_components/purellm/utils/history.py"
_spec = importlib.util.spec_from_file_location("purellm_history", _p)
history = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(history)
carry = history.carry_list_name


class CarryListTests(unittest.TestCase):
    def test_followup_add_without_list_gets_the_carried_list(self):
        # The observed failure: manage_list({'action': 'add', 'item': 'coffee filters 1406'}) on turn 4.
        self.assertEqual(carry({"action": "add", "item": "coffee filters"}, "Sandbox", "Yes, add coffee filters."), "Sandbox")
        self.assertEqual(carry({"action": "add", "item": "peanut butter", "list_name": ""}, "Costco", "Also peanut butter."), "Costco")
        self.assertEqual(carry({"action": "ADD", "item": "x", "list_name": None}, "Costco", "and x"), "Costco")

    def test_a_list_named_by_the_model_is_kept(self):
        self.assertIsNone(carry({"action": "add", "item": "milk", "list_name": "amazon"}, "Costco", "Also milk."))

    def test_an_utterance_that_mentions_a_list_is_left_alone(self):
        # The user named a target; if the model dropped it, the default path decides, not the carried list.
        self.assertIsNone(carry({"action": "add", "item": "milk"}, "Costco", "Add milk to the shopping list."))
        self.assertIsNone(carry({"action": "add", "item": "milk"}, "Costco", "Put milk on my list."))
        self.assertIsNone(carry({"action": "add", "item": "milk"}, "Costco", "Add milk to shopping."))

    def test_nothing_carried_means_no_change(self):
        self.assertIsNone(carry({"action": "add", "item": "milk"}, None, "Add milk."))
        self.assertIsNone(carry({"action": "add", "item": "milk"}, "", "Add milk."))

    def test_only_add_is_carried(self):
        for action in ("show", "remove", "complete", "clear", "list_all", ""):
            self.assertIsNone(carry({"action": action, "item": "milk"}, "Costco", "Also milk."), action)

    def test_bad_arguments_do_not_raise(self):
        self.assertIsNone(carry(None, "Costco", "Also milk."))
        self.assertIsNone(carry({}, "Costco", "Also milk."))
        self.assertEqual(carry({"action": "add"}, "Costco", None), "Costco")


if __name__ == "__main__":
    unittest.main()
