"""Alert Agent rules: fixed thresholds on the 24-hour forecast. No LLM in this file."""
from dataclasses import dataclass

LEVELS = {1: "advisory", 2: "warning", 3: "severe"}

# (threshold, level): the first threshold reached, from most severe, sets the level
STEPS = {
    "aqi": [(201, 3), (151, 2), (101, 1)],
    "heat": [(45, 3), (40, 2), (36, 1)],
    "cold": [(0, 3), (2, 2), (5, 1)],  # at or below
    "rain": [(15, 3), (5, 2), (1, 1)],  # mm in the target hour
    "uv": [(11, 3), (8, 2), (6, 1)],
    "wind": [(75, 3), (50, 2), (30, 1)],
}

LABELS = {
    "aqi": {1: "Unhealthy air for sensitive groups", 2: "Unhealthy air quality",
            3: "Very unhealthy or hazardous air quality"},
    "heat": {1: "Hot weather", 2: "Dangerous heat", 3: "Extreme heat"},
    "cold": {1: "Cold weather", 2: "Severe cold", 3: "Extreme cold"},
    "heat_stress": {1: "Humid heat", 2: "Dangerous humid heat"},
    "fog": {1: "Fog risk", 2: "Smog and fog risk"},
    "rain": {1: "Rain expected", 2: "Heavy rain", 3: "Intense rain"},
    "uv": {1: "High UV", 2: "Very high UV", 3: "Extreme UV"},
    "wind": {1: "Strong wind", 2: "Damaging wind risk", 3: "Severe wind"},
}

# template advice: (general public, sensitive groups, outdoor workers)
ADVICE = {
    "aqi": ("Reduce long or intense outdoor activity and keep windows closed.",
            "Children, older adults and people with asthma, heart or lung disease "
            "should stay indoors and keep their medication at hand.",
            "Wear a well-fitted N95-type mask, take regular breaks in clean indoor air "
            "and cut back on heavy exertion."),
    "heat": ("Drink plenty of water and avoid direct sun in the afternoon.",
             "Older adults, young children and people with chronic illness should stay "
             "in cool places and be checked on.",
             "Schedule heavy work for early morning or evening, take shaded breaks every "
             "hour and drink water regularly."),
    "cold": ("Dress in layers and limit time outdoors in the early morning and late evening.",
             "Older adults, infants and people with heart or breathing problems should "
             "stay warm indoors.",
             "Wear insulated clothing and gloves, and take warm breaks."),
    "heat_stress": ("Humid heat feels hotter than the thermometer says: slow down, rest in "
                    "the shade and drink water.",
                    "Older adults, children and people with chronic illness should stay in "
                    "cool, ventilated places.",
                    "Cut the pace of heavy work, take frequent shaded breaks and drink water."),
    "fog": ("Expect reduced visibility: drive slowly with fog lights on and allow extra time.",
            "People with breathing problems should avoid early-morning outdoor exposure.",
            "Road and outdoor workers should wear high-visibility clothing and limit work "
            "in the densest fog."),
    "rain": ("Carry rain protection, avoid flooded roads and allow extra travel time.",
             "Older adults and people with mobility problems should avoid slippery or "
             "waterlogged paths.",
             "Secure equipment, avoid electrical work in the wet and pause work at height."),
    "uv": ("Use sunscreen, a hat and sunglasses, and limit time in direct sun around midday.",
           "Children, older adults and people with sensitive skin or eye conditions should "
           "stay in the shade.",
           "Wear long sleeves and a wide-brimmed hat, and take regular breaks in the shade."),
    "wind": ("Secure loose objects and take care when driving high-sided vehicles.",
             "People with mobility problems should avoid exposed areas during gusts.",
             "Avoid work at height and near unsecured structures."),
}


@dataclass
class Alert:
    rule: str
    level: int
    headline: str
    detail: str
    public: str
    sensitive: str
    workers: str


def _ge(value, steps):
    for thr, lvl in steps:
        if value >= thr:
            return lvl
    return 0


def _le(value, steps):
    for thr, lvl in steps:
        if value <= thr:
            return lvl
    return 0


def make_alert(rule, level, detail):
    public, sensitive, workers = ADVICE[rule]
    if level == 3:
        public += " Avoid outdoor exertion where possible."
    return Alert(rule, level, f"{LABELS[rule][level]} ({LEVELS[level]})", detail,
                 public, sensitive, workers)


def evaluate(fc):
    """fc: dict with aqi, temp_c, humidity, uv_index, precip_mm, rain_prob, wind_kmh."""
    a, t, h = fc["aqi"], fc["temp_c"], fc["humidity"]
    uv, mm, p, w = fc["uv_index"], fc["precip_mm"], fc["rain_prob"], fc["wind_kmh"]
    alerts = []

    def add(rule, level, detail):
        if level:
            alerts.append(make_alert(rule, level, detail))

    add("aqi", _ge(a, STEPS["aqi"]), f"forecast AQI {a:.0f}")
    add("heat", _ge(t, STEPS["heat"]), f"forecast temperature {t:.1f} C")
    add("cold", _le(t, STEPS["cold"]), f"forecast temperature {t:.1f} C")
    stress = 2 if (t >= 35 and h >= 70) else 1 if (t >= 32 and h >= 70) else 0
    add("heat_stress", stress, f"{t:.1f} C with {h:.0f}% humidity")
    fog = 0
    if h >= 90 and w <= 6 and t <= 15:
        fog = 2 if a >= 150 else 1
    add("fog", fog, f"humidity {h:.0f}%, wind {w:.1f} km/h, {t:.1f} C, AQI {a:.0f}")
    rain = max(_ge(mm, STEPS["rain"]), 1 if p >= 0.7 else 0)
    add("rain", rain, f"{mm:.1f} mm in the hour, rain probability {p:.0%}")
    add("uv", _ge(uv, STEPS["uv"]), f"forecast UV index {uv:.1f}")
    add("wind", _ge(w, STEPS["wind"]), f"forecast wind {w:.0f} km/h")
    return sorted(alerts, key=lambda x: -x.level)