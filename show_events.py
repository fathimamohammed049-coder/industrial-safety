from db import init_db, get_events

init_db()
rows = get_events()
if not rows:
    print("No events yet.")
for time, level, reason in rows:
    print(time, "|", level, "|", reason)