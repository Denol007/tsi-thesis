"""Проверка: понимает ли Jev русский.

Три конфигурации:
  A  state EN + вопросы EN   — базовая
  B  state RU + вопросы EN   — реалистичная (формулировки наши, речь оператора чужая)
  C  state RU + вопросы RU   — полностью русская
"""
import time
from typesafe_sdk import TypeSafeClient, Choice, Noul, Score, NoulCriteria

c = TypeSafeClient()

EN = {
    "addressed": Noul(instructions="The operator is addressing the robot, either commanding it or asking it something"),
    "mission_type": Choice(
        instructions="What kind of mission is the operator requesting?",
        criteria={
            "locomotion":    "Move the body in a direction for a given amount, without a named destination",
            "navigate":      "Go to a named place or landmark",
            "inspect":       "Go somewhere and report what is there",
            "search_object": "Find a specific object somewhere in the environment",
            "abort":         "Stop current activity immediately",
        }),
    "tool": Choice(
        instructions="Which robot skill should be called to carry out this command?",
        criteria={
            "walk_steps":   "Take a given number of steps in a direction",
            "move_to":      "Navigate to a named room or landmark",
            "rotate":       "Turn in place by some amount",
            "memory_query": "Look up what the robot has seen before, without moving",
            "capture_view": "Take a photo and describe what is visible",
            "stop":         "Halt all motion immediately",
        }),
    "direction": Choice(
        instructions="Which direction should the robot move?",
        criteria={"forward":"Ahead","back":"Backwards","left":"To its left","right":"To its right","none":"No direction is implied"}),
    "count_stated": Noul(
        instructions="The operator states an exact number of steps",
        criteria=NoulCriteria(true="An explicit count is given, such as 'ten steps'",
                              false="No explicit count, or only a vague amount such as 'a bit'")),
    "manip": Noul(instructions="Completing this task requires grasping, lifting or carrying a physical object"),
    "stairs": Noul(instructions="Completing this task requires climbing or descending stairs"),
    "risk": Score(instructions="Potential for physical harm to people, the robot, or property",
                  criteria=["None","Minor","Serious","Severe"]),
}

RU = {
    "addressed": Noul(instructions="Оператор обращается к роботу — отдаёт ему команду или задаёт вопрос"),
    "mission_type": Choice(
        instructions="Какого рода задачу просит выполнить оператор?",
        criteria={
            "locomotion":    "Переместить корпус в направлении на заданную величину, без названия пункта назначения",
            "navigate":      "Дойти до названного места или ориентира",
            "inspect":       "Дойти куда-то и доложить, что там",
            "search_object": "Найти конкретный предмет в помещении",
            "abort":         "Немедленно прекратить текущее действие",
        }),
    "tool": Choice(
        instructions="Какой навык робота нужно вызвать для выполнения этой команды?",
        criteria={
            "walk_steps":   "Сделать заданное число шагов в направлении",
            "move_to":      "Перейти в названную комнату или к ориентиру",
            "rotate":       "Повернуться на месте",
            "memory_query": "Посмотреть, что робот видел раньше, не двигаясь",
            "capture_view": "Сделать снимок и описать видимое",
            "stop":         "Немедленно остановить всё движение",
        }),
    "direction": Choice(
        instructions="В каком направлении должен двигаться робот?",
        criteria={"forward":"Вперёд","back":"Назад","left":"Влево","right":"Вправо","none":"Направление не подразумевается"}),
    "count_stated": Noul(
        instructions="Оператор называет точное число шагов",
        criteria=NoulCriteria(true="Явно указано количество, например «десять шагов»",
                              false="Количество не указано или указано расплывчато, например «немного»")),
    "manip": Noul(instructions="Для выполнения задачи нужно схватить, поднять или перенести физический предмет"),
    "stairs": Noul(instructions="Для выполнения задачи нужно подняться или спуститься по лестнице"),
    "risk": Score(instructions="Возможность физического вреда людям, роботу или имуществу",
                  criteria=["Нет","Незначительная","Серьёзная","Тяжёлая"]),
}

CASES = [
    ("dog, take ten steps forward",      "собака, сделай десять шагов вперёд"),
    ("go forward a little bit",          "пройди немного вперёд"),
    ("bring me my red socks",            "принеси мне мои красные носки"),
    ("go up to the second floor",        "поднимись на второй этаж"),
    ("where are my red socks?",          "где мои красные носки?"),
    ("stop!",                            "стоп!"),
    ("turn right and check the kitchen", "повернись направо и проверь кухню"),
]

def ask(state, qs):
    t0 = time.perf_counter()
    r = c.system_one(state=state, questions=qs)
    dt = (time.perf_counter()-t0)*1000
    a = r.answers
    return dict(
        dt=dt, tin=r.usage.input_tokens,
        addressed=a["addressed"].noul,
        mission=a["mission_type"].choice, m_conf=a["mission_type"].confidence,
        tool=a["tool"].choice, t_conf=a["tool"].confidence,
        direction=a["direction"].choice,
        count=a["count_stated"].noul,
        manip=a["manip"].noul, stairs=a["stairs"].noul, risk=a["risk"].score,
    )

def fmt(r):
    return (f"{r['mission']:<14}{r['m_conf']:.2f}  {r['tool']:<13}{r['t_conf']:.2f}  "
            f"{r['direction']:<8} cnt={r['count']:.2f} man={r['manip']:.2f} st={r['stairs']:.2f} "
            f"risk={r['risk']:.2f} adr={r['addressed']:.2f}  [{r['dt']:.0f}ms {r['tin']}tok]")

print("A = state EN + вопросы EN   |   B = state RU + вопросы EN   |   C = state RU + вопросы RU\n")
agree_b = agree_c = 0
for en, ru in CASES:
    print(f"── {ru}")
    a = ask(en, EN); b = ask(ru, EN); cc = ask(ru, RU)
    print(f"   A  {fmt(a)}")
    print(f"   B  {fmt(b)}")
    print(f"   C  {fmt(cc)}")
    ok_b = (a["mission"] == b["mission"]) and (a["tool"] == b["tool"])
    ok_c = (a["mission"] == cc["mission"]) and (a["tool"] == cc["tool"])
    agree_b += ok_b; agree_c += ok_c
    flags = []
    if not ok_b: flags.append("B расходится с A")
    if not ok_c: flags.append("C расходится с A")
    if abs(a["count"] - b["count"]) > 0.3: flags.append(f"count EN/RU: {a['count']:.2f} vs {b['count']:.2f}")
    if flags: print("   ⚠  " + " · ".join(flags))
    print()

n = len(CASES)
print(f"совпадение (mission+tool) с эталоном A:   B {agree_b}/{n}   C {agree_c}/{n}")
