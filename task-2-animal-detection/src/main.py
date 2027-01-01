import tkinter as tk
from tkinter import messagebox


def main():
    try:
        from gui import AnimalApp
    except ImportError as error:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Missing dependency",
            f"{error}\n\nActivate .venv and run:\npip install -r requirements.txt")
        root.destroy()
        return
    root = tk.Tk()
    AnimalApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
