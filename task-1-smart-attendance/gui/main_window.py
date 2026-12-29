"""
main_window.py
The main window: header, five tabs and a status bar. The tabs show their
messages through show_info / show_warning / show_error / ask_yes_no /
show_text, so everything is shown in one consistent way.
"""

import tkinter as tk
from tkinter import messagebox, ttk

from gui.dashboard_tab import DashboardTab
from gui.records_tab import RecordsTab
from gui.registration_tab import RegistrationTab
from gui.settings_tab import SettingsTab
from gui.training_tab import TrainingTab
from gui.widgets import show_text_dialog

# ---------- UI theme (formal corporate look) ----------
HEADER_COLOR = "#1F3A5F"     # navy
HEADER_SUBTEXT = "#B8C7DC"   # light blue-grey
ACCENT_COLOR = "#0E9AA7"     # teal accent
UI_BG = "#F4F6F9"            # page background
UI_CARD = "#FFFFFF"
UI_TEXT = "#1E293B"
UI_MUTED = "#64748B"
UI_BORDER = "#D5DCE6"
UI_FONT = "Segoe UI"

STATUS_COLORS = {
    "info": "#1F3A5F",
    "success": "#15803D",
    "warning": "#B45309",
    "error": "#B91C1C",
}


class MainWindow(tk.Tk):
    def __init__(self, context) -> None:
        super().__init__()
        self.context = context
        self.title("AI-Based Smart Attendance and Emotion Detection System")
        self.minsize(1000, 640)
        self.configure(bg=UI_BG)
        try:
            self.state("zoomed")          # start maximized (Windows)
        except tk.TclError:
            pass 
        self._apply_style()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _apply_style(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")

        # ----- global defaults -----
        style.configure(".", font=(UI_FONT, 10), background=UI_BG,
                        foreground=UI_TEXT, bordercolor=UI_BORDER,
                        troughcolor="#E5EAF1", focuscolor=UI_BG)
        style.configure("TFrame", background=UI_BG)
        style.configure("TLabel", background=UI_BG, foreground=UI_TEXT)
        style.configure("TSeparator", background=UI_BORDER)

        # ----- notebook / tabs -----
        style.configure("TNotebook", background=UI_BG, borderwidth=0,
                        tabmargins=(12, 8, 12, 0))
        style.configure("TNotebook.Tab", padding=(18, 9),
                        font=(UI_FONT, 10, "bold"),
                        background="#DCE3EC", foreground=UI_MUTED,
                        borderwidth=0)
        style.map("TNotebook.Tab",
                  background=[("selected", UI_CARD), ("active", "#E9EEF5")],
                  foreground=[("selected", HEADER_COLOR), ("active", HEADER_COLOR)])

        # ----- Start / Stop buttons (names unchanged) -----
        for name, normal, hover, pressed in (
                ("Start", "#15803D", "#16A34A", "#166534"),
                ("Stop", "#B91C1C", "#DC2626", "#991B1B")):
            style.configure(f"{name}.TButton", font=(UI_FONT, 11, "bold"),
                            padding=10, foreground="white", background=normal,
                            borderwidth=0, relief="flat")
            style.map(f"{name}.TButton",
                      background=[("disabled", "#CBD5E1"), ("pressed", pressed),
                                  ("active", hover)],
                      foreground=[("disabled", "#94A3B8")])

        # ----- normal buttons (used by the other tabs) -----
        style.configure("TButton", font=(UI_FONT, 10, "bold"), padding=(14, 7),
                        foreground="white", background=HEADER_COLOR,
                        borderwidth=0, relief="flat")
        style.map("TButton",
                  background=[("disabled", "#CBD5E1"), ("pressed", "#14283F"),
                              ("active", "#2B4F7F")],
                  foreground=[("disabled", "#94A3B8")])

        # ----- tables -----
        style.configure("Treeview", rowheight=26, background=UI_CARD,
                        fieldbackground=UI_CARD, foreground=UI_TEXT,
                        bordercolor=UI_BORDER, borderwidth=0)
        style.configure("Treeview.Heading", font=(UI_FONT, 10, "bold"),
                        background=HEADER_COLOR, foreground="white",
                        relief="flat", padding=(6, 5))
        style.map("Treeview.Heading", background=[("active", "#2B4F7F")])
        style.map("Treeview",
                  background=[("selected", "#2B4F7F")],
                  foreground=[("selected", "white")])

        # ----- inputs -----
        style.configure("TEntry", fieldbackground=UI_CARD, foreground=UI_TEXT,
                        bordercolor=UI_BORDER, lightcolor=UI_BORDER,
                        darkcolor=UI_BORDER, padding=5)
        style.map("TEntry", bordercolor=[("focus", ACCENT_COLOR)],
                  lightcolor=[("focus", ACCENT_COLOR)],
                  darkcolor=[("focus", ACCENT_COLOR)])
        style.configure("TCombobox", fieldbackground=UI_CARD, background=UI_CARD,
                        foreground=UI_TEXT, bordercolor=UI_BORDER,
                        arrowcolor=HEADER_COLOR, padding=5)
        style.map("TCombobox", fieldbackground=[("readonly", UI_CARD)],
                  bordercolor=[("focus", ACCENT_COLOR)])
        style.configure("TSpinbox", fieldbackground=UI_CARD, foreground=UI_TEXT,
                        bordercolor=UI_BORDER, arrowcolor=HEADER_COLOR, padding=4)
        style.configure("TCheckbutton", background=UI_BG, foreground=UI_TEXT)
        style.configure("TRadiobutton", background=UI_BG, foreground=UI_TEXT)

        # ----- containers / progress / scrollbars -----
        style.configure("TLabelframe", background=UI_BG, bordercolor=UI_BORDER,
                        relief="solid", borderwidth=1)
        style.configure("TLabelframe.Label", background=UI_BG,
                        foreground=HEADER_COLOR, font=(UI_FONT, 10, "bold"))
        style.configure("Horizontal.TProgressbar", background=ACCENT_COLOR,
                        troughcolor="#E5EAF1", bordercolor=UI_BORDER,
                        thickness=14)
        style.configure("TScrollbar", background="#CBD5E1", troughcolor="#EEF2F7",
                        bordercolor=UI_BORDER, arrowcolor=HEADER_COLOR,
                        relief="flat")
        style.map("TScrollbar", background=[("active", "#94A3B8")])

        # ----- status bar -----
        style.configure("Status.TLabel", background="#E9EEF5",
                        foreground=STATUS_COLORS["info"], font=(UI_FONT, 10))

    def _build(self) -> None:
        header = tk.Frame(self, bg=HEADER_COLOR)
        header.pack(fill="x")
        tk.Label(header, text="AI-Based Smart Attendance and Emotion Detection System",
                 bg=HEADER_COLOR, fg="white",
                 font=(UI_FONT, 17, "bold")).pack(anchor="w", padx=20, pady=(12, 0))
        tk.Label(header, text="Face Recognition  |  Emotion Detection  |  CSV / Excel Records",
                 bg=HEADER_COLOR, fg=HEADER_SUBTEXT,
                 font=(UI_FONT, 10)).pack(anchor="w", padx=20, pady=(0, 12))
        # thin accent line under the header
        tk.Frame(self, bg=ACCENT_COLOR, height=3).pack(fill="x")

        self.status_var = tk.StringVar(value="Ready.")
        self.status_label = ttk.Label(self, textvariable=self.status_var,
                                      anchor="w", padding=(16, 7),
                                      style="Status.TLabel")
        self.status_label.pack(side="bottom", fill="x")
        ttk.Separator(self, orient="horizontal").pack(side="bottom", fill="x")

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True)

        # The tabs only reach each other inside their methods, never while
        # they are being created, so the creation order is free.
        self.dashboard = DashboardTab(self.notebook, self)
        self.registration = RegistrationTab(self.notebook, self)
        self.training = TrainingTab(self.notebook, self)
        self.records = RecordsTab(self.notebook, self)
        self.settings_tab = SettingsTab(self.notebook, self)
        for tab, title in ((self.dashboard, "Dashboard"),
                           (self.registration, "Registration"),
                           (self.training, "Training"),
                           (self.records, "Records"),
                           (self.settings_tab, "Settings")):
            self.notebook.add(tab, text=f"  {title}  ")
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    def _on_tab_changed(self, _event) -> None:
        tab = self.nametowidget(self.notebook.select())
        if hasattr(tab, "on_show"):
            tab.on_show()

    # ---------- messages used by every tab ----------
    def set_status(self, message: str, level: str = "info") -> None:
        """Show a message in the status bar. level: info/success/warning/error."""
        self.status_var.set(f"\u25CF  {message}")
        self.status_label.configure(
            foreground=STATUS_COLORS.get(level, STATUS_COLORS["info"]))

    def show_info(self, title: str, message: str) -> None:
        messagebox.showinfo(title, message)

    def show_warning(self, title: str, message: str) -> None:
        messagebox.showwarning(title, message)

    def show_error(self, title: str, message: str) -> None:
        messagebox.showerror(title, message)

    def ask_yes_no(self, title: str, message: str) -> bool:
        return messagebox.askyesno(title, message)

    def show_text(self, title: str, text: str) -> None:
        show_text_dialog(self, title, text)

    # ---------- closing ----------
    def on_close(self) -> None:
        busy = []
        if self.dashboard.controller is not None:
            busy.append("attendance is running")
        if self.registration.is_capturing:
            busy.append("a registration capture is running")
        if self.training.is_running:
            busy.append("model training is running")
        if busy and not messagebox.askokcancel(
                "Exit", f"Currently {' and '.join(busy)}. Stop it and exit?"):
            return
        self.registration.shutdown()
        self.training.shutdown()
        self.dashboard.shutdown()
        self.destroy()