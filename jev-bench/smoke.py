import time, json
from typesafe_sdk import TypeSafeClient, Choice, Noul, Score, NoulCriteria

c = TypeSafeClient()

INTAKE = {
    "addressed_to_robot": Noul(instructions="The operator is giving a command to the robot, rather than talking about something else"),
    "mission_type": Choice(
        instructions="What kind of mission is the operator requesting?",
        criteria={
            "locomotion":    "Move the body in a direction for a given amount, without a named destination",
            "navigate":      "Go to a named place or landmark",
            "inspect":       "Go somewhere and report what is there",
            "search_object": "Find a specific object somewhere in the environment",
            "recall":        "Answer from memory of past observations, no movement needed",
            "return_home":   "Go back to the dock or start position",
            "abort":         "Stop current activity immediately",
        }),
    "tool": Choice(
        instructions="Which robot skill should be called to carry out this command?",
        criteria={
            "walk_steps":   "Take a given number of steps in a direction",
            "move_to":      "Navigate to a named room or landmark",
            "rotate":       "Turn in place by some amount",
            "stand_sit":    "Change posture between standing and sitting",
            "capture_view": "Take a photo and describe what is visible",
            "stop":         "Halt all motion immediately",
        }),
    "direction": Choice(
        instructions="Which direction should the robot move?",
        criteria={"forward": "Ahead", "back": "Backwards", "left": "To its left", "right": "To its right", "none": "No direction is implied"}),
    "count_stated": Noul(
        instructions="The operator states an exact number of steps",
        criteria=NoulCriteria(true="An explicit count is given, such as 'ten steps'",
                              false="No explicit count, or only a vague amount such as 'a bit'")),
    "distance_band": Choice(
        instructions="How far does the operator want the robot to move?",
        criteria={"step": "A small adjustment, under a meter",
                  "short": "A few steps, roughly one to two meters",
                  "medium": "Across a room, roughly three to five meters",
                  "long": "To another part of the building"}),
    "needs_manipulation": Noul(instructions="Completing this task requires grasping, lifting or carrying a physical object"),
    "needs_stairs": Noul(instructions="Completing this task requires climbing or descending stairs"),
    "risk": Score(instructions="Potential for physical harm to people, the robot, or property",
                  criteria=["None", "Minor", "Serious", "Severe"]),
}

CASES = [
    "dog, take ten steps forward",
    "go forward a little bit",
    "bring me my red socks",
    "go up to the second floor",
    "where are my red socks?",
    "stop!",
]

for text in CASES:
    t0 = time.perf_counter()
    r = c.system_one(state=text, questions=INTAKE)
    dt = (time.perf_counter() - t0) * 1000
    a = r.answers
    print(f"\n=== {text!r}   [{dt:.0f} ms]")
    print(f"  addressed={a['addressed_to_robot'].noul:.2f}  mission={a['mission_type'].choice} (conf {a['mission_type'].confidence:.2f})")
    print(f"  tool={a['tool'].choice} (conf {a['tool'].confidence:.2f})  dir={a['direction'].choice}")
    print(f"  count_stated={a['count_stated'].noul:.2f}  band={a['distance_band'].choice} (conf {a['distance_band'].confidence:.2f})")
    print(f"  manip={a['needs_manipulation'].noul:.2f}  stairs={a['needs_stairs'].noul:.2f}  risk={a['risk'].score:.2f}")
    print(f"  usage: in={r.usage.input_tokens} out={r.usage.output_tokens}  model={r.model}")
