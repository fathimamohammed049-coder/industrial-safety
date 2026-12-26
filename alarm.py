import threading
import time

try:
    import winsound          # built into Windows, nothing to install
except ImportError:
    winsound = None

ALARM_GAP = 3                # minimum seconds between alarms
_last_alarm = 0


def _beep(level):
    if winsound is None:
        print("ALARM:", level)
        return
    if level == "CRITICAL":
        for _ in range(3):
            winsound.Beep(1800, 200)   # three fast high beeps
    else:
        winsound.Beep(1000, 400)       # one slower beep


def trigger_alarm(level):
    """Sound the alarm without freezing the video."""
    global _last_alarm
    if time.time() - _last_alarm < ALARM_GAP:
        return
    _last_alarm = time.time()
    threading.Thread(target=_beep, args=(level,), daemon=True).start()