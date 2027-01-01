from tkinter import messagebox


def summary(people):
    asleep = [p for p in people if p["status"] == "SLEEPING"]
    awake = sum(p["status"] == "AWAKE" for p in people)
    lines = [f"Total People: {len(people)}", f"Sleeping People: {len(asleep)}",
             f"Awake People: {awake}",
             f"Unknown (eyes not readable): {len(people) - len(asleep) - awake}"]
    if asleep:
        lines.append("\nSleeping People Details:")
        for p in asleep:
            age = "Age Not Detected" if p["age"] is None else f"Estimated Age {p['age']}"
            lines.append(f"Person {p['person']}: {age}")
    return "\n".join(lines)


def show_results(people, note=""):
    messagebox.showinfo("Drowsiness Detection Results", note + summary(people))
