def risk_score(no_helmet, no_vest, in_zone):
    """Give points for each problem. Higher = more dangerous."""
    score = 0
    if no_helmet:
        score += 2
    if no_vest:
        score += 1
    if in_zone:
        score += 3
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


# This part only runs when you run risk.py directly (a quick self-test)
if __name__ == "__main__":
    tests = [
        (False, False, False, "LOW"),
        (False, True,  False, "MEDIUM"),
        (True,  True,  False, "HIGH"),
        (False, False, True,  "HIGH"),
        (True,  True,  True,  "CRITICAL"),
    ]
    for helmet, vest, zone, expected in tests:
        got = risk_level(risk_score(helmet, vest, zone))
        print("OK  " if got == expected else "FAIL", helmet, vest, zone, "->", got)