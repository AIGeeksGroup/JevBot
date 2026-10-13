"""Atomic typed choices on observed facts, following TypeSafe's published API patterns.

The cloud-facing policy never accepts an evaluator, BDDL problem, or goal list.
Arithmetic, IK and physical measurements stay in the adapter. Policies receive
English descriptions, public scene geometry, and model-selected action history.
"""
import copy
import random
from protocol import InterfaceFault, PolicyFailure, assert_policy_input

OPERATIONS = {
    "on": "Put a movable object on a surface or named spatial region.",
    "in": "Put a movable object inside a container or drawer region.",
    "open": "Open a physical drawer or door, including to access its contents.",
    "close": "Close a physical drawer or door.",
    "turnon": "Turn on a physical stove knob or switch.",
    "turnoff": "Turn off a physical stove knob or switch.",
    "finish": "The entire instruction has already been completed; no more robot action is needed."
}
PLACE_INTENTS = {
    "approach": "Not held and gripper not aligned, or not held and far from both approach and grasp points: move to approach point and align with open fingers.",
    "descend": "Not held, aligned, near the approach point but not yet at the grasp point: descend to the grasp point with open fingers.",
    "grasp": "Near the grasp point and gripper aligned, not held: close fingers around the object.",
    "lift": "Held, relation not achieved, below transport height, and lowering is not in progress: raise it clear of support.",
    "carry": "Held above transport height, relation not achieved, not aligned with destination: transport toward it.",
    "lower": "Held, relation not achieved, aligned with destination, and either at transport height or lowering already in progress: lower to make contact.",
    "release": "Selected relation achieved and fingers not open: open fingers in place.",
    "withdraw": "Selected relation achieved and fingers open, but gripper not withdrawn: retreat upward.",
    "subtask_done": "The selected relation is physically satisfied, fingers are open, and the gripper has retreated."
}
ARTICULATE_INTENTS = {
    "approach": "Handle is not near: approach with open fingers.",
    "grasp": "Handle is near but not gripped: close fingers around the handle.",
    "manipulate": "Handle gripped, selected articulation not achieved: move along its joint path.",
    "release": "Selected articulation achieved: open the fingers.",
    "withdraw": "Selected articulation achieved and fingers open: move away from handle.",
    "subtask_done": "Selected articulation achieved and gripper has withdrawn."
}


def choice(instructions, criteria):
    if len(criteria) < 2:
        criteria = dict(criteria, unavailable="There is no physically applicable alternative.")
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


class JevPolicy:
    def __init__(self, client, order_seed):
        self.client = client
        self.rng = random.Random(order_seed)
        self.planning_calls = 0
        self.intent_calls = 0
        self.motor_calls = 0

    def ask(self, state, questions):
        assert_policy_input(state)
        assert_policy_input(questions)
        questions = copy.deepcopy(questions)
        # Freeze seeded option shuffling; avoid one option always being first.
        for q in questions.values():
            items = list(q["criteria"].items())
            self.rng.shuffle(items)
            q["criteria"] = dict(items)
        return self.client.decide(state, questions)["answers"]

    def plan(self, scene, rejected):
        state = dict(scene, rejected_model_actions=copy.deepcopy(rejected))
        movable = {x["name"]: x["description"] for x in scene["objects"] if x["movable"]}
        articulated = {x["name"]: x["description"] for x in scene["articulated"]}
        destinations = {x["name"]: x["description"] for x in scene["objects"] + scene["regions"]}
        # Official function-calling pattern: function plus closed-set arguments
        # in one request; only consume the arguments for the chosen function.
        qs = {
            "operation": choice("Choose the next operation from the instruction, current scene and completed operations. Never treat the instruction itself as proof that it is completed.", OPERATIONS),
            "movable_source": choice("If the next operation is on/in, which movable object should the robot manipulate? Resolve spatial references from the observed scene. Otherwise choose not_applicable.", dict(movable, not_applicable="No movable source is needed.")),
            "destination": choice("If the next operation is on/in, choose its destination. Prefer a named contain region for in. Otherwise choose not_applicable.", dict(destinations, not_applicable="No destination is needed.")),
            "articulated_source": choice("If the next operation is open/close/turnon/turnoff, which physical joint region is meant? Otherwise choose not_applicable.", dict(articulated, not_applicable="No articulated source is needed."))
        }
        answers = self.ask(state, qs)
        self.planning_calls += 1
        op = answers["operation"]["choice"]
        if op == "finish":
            return None
        if op in ("on", "in"):
            source = answers["movable_source"]["choice"]
            target = answers["destination"]["choice"]
            if source not in movable or target not in destinations:
                raise PolicyFailure("Model selected an inapplicable source/destination")
            return [op, source, target]
        source = answers["articulated_source"]["choice"]
        if source not in articulated:
            raise PolicyFailure("Model selected an inapplicable articulated object")
        return [op, source]

    def intent(self, operation, facts):
        criteria = PLACE_INTENTS if operation["kind"] == "place" else ARTICULATE_INTENTS
        q = choice("Choose the next physical intent using the selected operation and current observed facts. Subtask completion refers only to this operation, not the entire instruction.", criteria)
        answers = self.ask({"selected_operation": operation["selected"], "observed_facts": facts}, {"intent": q})
        self.intent_calls += 1
        return answers["intent"]["choice"]

    def motor(self, intent, context):
        qs = {axis: choice(f"Choose motion along world {axis}, using the precomputed target direction in axis_facts.{axis}. Preserve zero alignment; do not recalculate numeric comparisons.",
                           {"positive": "Move in the positive axis direction.", "negative": "Move in the negative axis direction.", "stay": "Do not move along this axis."}) for axis in "xyz"}
        qs["fingers"] = choice("Choose finger action. For grasp/lift/carry/lower/manipulate keep or close the grasp. For approach/descend/release/withdraw use open fingers.",
                                {"open": "Open fingers.", "close": "Close fingers.", "stay": "Keep the current finger target."})
        answers = self.ask({"intent": intent, **context}, qs)
        self.motor_calls += 1
        return {name: answer["choice"] for name, answer in answers.items()}

    def summary(self):
        return {"planning_calls": self.planning_calls, "intent_calls": self.intent_calls, "motor_calls": self.motor_calls}
