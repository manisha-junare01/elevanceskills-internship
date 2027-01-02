import tkinter as tk
from tkinter import messagebox


def main():
    try:
        from gui import SignApp
    except ImportError as error:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Missing package", f"{error}\n\nRun: pip install -r requirements.txt")
        root.destroy()
        return
    root = tk.Tk()
    SignApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
