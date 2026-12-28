def risk_score(no_helmet, no_vest, in_zone, near_machine=False):
    """Give points for each problem. Higher = more dangerous."""
    score = 0
    if no_helmet:
        score += 2
    if no_vest:
        score += 1
    if in_zone:
        score += 3
    if near_machine:
        score += 2
    return score


def risk_level(score):
    """Turn points into a level name."""
    if score == 0:
        return "LOW"
    elif score <= 2:
        return "MEDIUM"
    elif score <= 4:
        return "HIGH"
    else:
        return "CRITICAL"


# Quick self-test: runs only when you run risk.py directly
if __name__ == "__main__":
    tests = [
        (False, False, False, False, "LOW"),
        (False, True,  False, False, "MEDIUM"),
        (True,  True,  False, False, "HIGH"),
        (False, False, False, True,  "MEDIUM"),
        (True,  False, False, True,  "HIGH"),
        (True,  True,  False, True,  "CRITICAL"),
        (True,  True,  True,  False, "CRITICAL"),
    ]
    for helmet, vest, zone, machine, expected in tests:
        got = risk_level(risk_score(helmet, vest, zone, machine))
        print("OK  " if got == expected else "FAIL", helmet, vest, zone, machine, "->", got)