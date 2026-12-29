"""
widgets.py
Small helpers shared by the tabs: tables, images and a text dialog.
"""

import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

# ---------- UI theme (formal corporate look) ----------
UI_BG = "#F4F6F9"
UI_CARD = "#FFFFFF"
UI_NAVY = "#1F3A5F"
UI_TEXT = "#1E293B"
UI_BORDER = "#D5DCE6"
UI_ROW_ALT = "#EEF3F9"
UI_VIDEO_BG = "#0B1B2E"


def make_tree(parent, columns, height: int = 8) -> ttk.Treeview:
    """columns: ((key, title, width), ...). Returns the Treeview."""
    frame = ttk.Frame(parent)
    frame.pack(fill="both", expand=True, padx=8, pady=8)
    tree = ttk.Treeview(frame, columns=[c[0] for c in columns],
                        show="headings", height=height)
    for key, title, width in columns:
        tree.heading(key, text=title)
        tree.column(key, width=width, anchor="w")
    tree.tag_configure("even", background=UI_CARD)
    tree.tag_configure("odd", background=UI_ROW_ALT)
    scrollbar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scrollbar.set)
    tree.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")
    return tree


def fill_tree(tree: ttk.Treeview, rows, tags=None) -> None:
    """Replace the table content. tags: optional list (one tag per row)."""
    tree.delete(*tree.get_children())
    for index, values in enumerate(rows):
        if tags:
            tag = (tags[index],)
        else:
            tag = ("odd" if index % 2 else "even",)
        tree.insert("", "end", values=values, tags=tag)


def bgr_to_photo(image_bgr, width: int, height: int) -> ImageTk.PhotoImage:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb).resize((width, height)))


def black_photo(width: int, height: int) -> ImageTk.PhotoImage:
    return ImageTk.PhotoImage(Image.new("RGB", (width, height), UI_VIDEO_BG))


def show_text_dialog(parent, title: str, text: str) -> tk.Toplevel:
    """A scrollable, read-only text window (used for long messages)."""
    window = tk.Toplevel(parent)
    window.title(title)
    window.configure(bg=UI_BG)
    window.transient(parent)
    body = ttk.Frame(window, padding=14)
    body.pack(fill="both", expand=True)
    box = tk.Text(body, width=90, height=20, wrap="word", font=("Consolas", 10),
                  bg=UI_CARD, fg=UI_TEXT, relief="flat", bd=0, padx=10, pady=8,
                  highlightthickness=1, highlightbackground=UI_BORDER,
                  highlightcolor=UI_NAVY)
    scrollbar = ttk.Scrollbar(body, command=box.yview)
    box.configure(yscrollcommand=scrollbar.set)
    box.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")
    box.insert("1.0", text)
    box.configure(state="disabled")
    ttk.Button(window, text="Close", command=window.destroy).pack(pady=(0, 14))
    return window