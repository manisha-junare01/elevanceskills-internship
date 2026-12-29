def __init__(self, context) -> None:
    super().__init__()
    self.context = context
    self.title("AI-Based Smart Attendance and Emotion Detection System")
    self.minsize(1000, 640)
    self.configure(bg=UI_BG)
    try:
        self.state("zoomed")          # start maximized (Windows)
    except tk.TclError:
        pass                          # other systems: normal size
    self._apply_style()
    self._build()
    self.protocol("WM_DELETE_WINDOW", self.on_close)