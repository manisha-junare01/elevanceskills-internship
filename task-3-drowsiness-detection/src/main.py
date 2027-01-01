from tkinter import Tk, messagebox


def main():
    root = Tk()
    try:
        from src.gui import App
        App(root)
    except Exception as error:
        messagebox.showerror("Startup error", str(error))
        root.destroy()
        return
    root.mainloop()
