"""Shared layout, controls and appearance for the desktop workspaces."""

from __future__ import annotations

from pathlib import Path
import plistlib
import sys
import tkinter as tk
from tkinter import ttk


PALETTES = {
    "light": ("#eef2f6", "#ffffff", "#172637", "#526479", "#c7d0dc", "#176d83", "#d5edf3"),
    "dark": ("#18212c", "#222e3b", "#eaf1f8", "#b4c4d4", "#536578", "#6dd3e8", "#284b5f"),
}

# A single 20-unit outline grid for workbench commands. Each tuple is a stroke.
ICONS = {
    "new": (((5, 2), (12, 2), (16, 6), (16, 18), (5, 18), (5, 2)), ((8, 11), (13, 11)), ((10.5, 8.5), (10.5, 13.5))),
    "open": (((2, 16), (2, 5), (7, 5), (9, 7), (16, 7), (16, 9)), ((2, 16), (5, 9), (18, 9), (15, 16), (2, 16))),
    "save": (((3, 3), (15, 3), (17, 5), (17, 17), (3, 17), (3, 3)), ((7, 3), (7, 8), (13, 8), (13, 3)), ((6, 17), (6, 12), (14, 12), (14, 17))),
    "undo": (((8, 4), (3, 9), (8, 14)), ((3, 9), (12, 9), (16, 11), (16, 16))),
    "redo": (((12, 4), (17, 9), (12, 14)), ((17, 9), (8, 9), (4, 11), (4, 16))),
    "queue": (((3, 5), (5, 5)), ((8, 5), (17, 5)), ((3, 10), (5, 10)), ((8, 10), (17, 10)), ((3, 15), (5, 15)), ((8, 15), (17, 15))),
    "maximize": (((3, 8), (3, 3), (8, 3)), ((12, 3), (17, 3), (17, 8)), ((17, 12), (17, 17), (12, 17)), ((8, 17), (3, 17), (3, 12))),
}


def system_dark():
    if sys.platform == "darwin":
        try:
            with (Path.home() / "Library/Preferences/.GlobalPreferences.plist").open("rb") as config:
                return plistlib.load(config).get("AppleInterfaceStyle") == "Dark"
        except (OSError, ValueError, plistlib.InvalidFileException):
            return False
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
                return winreg.QueryValueEx(key, "AppsUseLightTheme")[0] == 0
        except OSError:
            return False
    return False


def apply_theme(root, mode):
    dark = mode == "dark" or (mode == "system" and system_dark())
    background, panel, ink, muted, border, accent, selected = PALETTES["dark" if dark else "light"]
    style = ttk.Style(root)
    if style.theme_use() != "clam":
        style.theme_use("clam")
    style.configure(".", background=background, foreground=ink, fieldbackground=panel,
                    bordercolor=border, lightcolor=border, darkcolor=border, selectbackground=selected,
                    selectforeground=ink, arrowcolor=ink, insertcolor=ink, troughcolor=background)
    style.configure("TButton", padding=(8, 4), width=0, borderwidth=1, relief="flat", focuscolor=accent)
    style.map("TButton", background=[("pressed", selected), ("active", panel)],
              foreground=[("disabled", muted)])
    style.configure("Tool.TButton", padding=(5, 4), anchor="center")
    style.map("Tool.TButton", background=[("pressed", selected), ("selected", selected), ("active", panel)],
              foreground=[("disabled", muted), ("selected", accent)])
    style.configure("Primary.TButton", background=accent, foreground="#18212c" if dark else "#ffffff")
    style.map("Primary.TButton", background=[("disabled", background), ("active", accent)],
              foreground=[("disabled", muted)])
    style.configure("TNotebook", tabmargins=(0, 0, 0, 0), borderwidth=0)
    style.configure("TNotebook.Tab", padding=(13, 7), focuscolor=accent)
    style.map("TNotebook.Tab", background=[("selected", panel), ("active", selected)],
              foreground=[("selected", accent)])
    style.configure("Treeview", background=panel, fieldbackground=panel, rowheight=max(22, int(root.winfo_fpixels("17p"))))
    style.map("Treeview", background=[("selected", selected)], foreground=[("selected", ink)])
    style.map("TCombobox", fieldbackground=[("readonly", panel)], selectbackground=[("readonly", selected)],
              selectforeground=[("readonly", ink)])
    style.configure("TProgressbar", background=accent)
    style.configure("FileDrop.TLabel", background=panel, foreground=muted, borderwidth=1, relief="solid", padding=6)
    style.configure("ActiveFileDrop.TLabel", background=selected, foreground=accent, borderwidth=1, relief="solid", padding=6)
    root.configure(background=background)
    root.option_add("*TCombobox*Listbox.background", panel)
    root.option_add("*TCombobox*Listbox.foreground", ink)
    return {"background": background, "panel": panel, "ink": ink, "muted": muted,
            "border": border, "accent": accent, "selected": selected, "dark": dark}


def toolbar_icons(root, ink, paths=ICONS):
    try:
        from PIL import Image, ImageDraw, ImageTk
    except ImportError:
        return {}
    size = max(16, round(root.winfo_fpixels("14p")))
    scale = size / 5
    icons = {}
    for name, strokes in paths.items():
        image = Image.new("RGBA", (size * 4, size * 4))
        draw = ImageDraw.Draw(image)
        for stroke in strokes:
            draw.line([(round(x * scale), round(y * scale)) for x, y in stroke], fill=ink, width=round(scale * 1.55))
        icons[name] = ImageTk.PhotoImage(image.resize((size, size), Image.Resampling.LANCZOS), master=root)
    return icons


def button_row_layout(parent, controls, *, gap=3):
    """Return a layout callback that wraps controls at their requested widths."""
    controls = tuple(controls)
    rows = [ttk.Frame(parent) for _ in controls]
    # The controls are Tk siblings of their geometry containers.
    for control in controls:
        control.lift()

    def arrange(width):
        row, column, used = 0, 0, 0
        for control in controls:
            required = control.winfo_reqwidth() + gap
            if column and used + required > width:
                row, column, used = row + 1, 0, 0
            control.grid(in_=rows[row], row=0, column=column, padx=(0, gap), sticky="w")
            column += 1
            used += required
        for index, line in enumerate(rows[:row + 1]):
            line.grid(row=index, column=0, sticky="w")
        for line in rows[row + 1:]:
            line.grid_remove()

    return arrange


def hint(widget, text):
    timer = window = None

    def hide(_event=None):
        nonlocal timer, window
        if timer is not None:
            widget.after_cancel(timer)
            timer = None
        if window is not None:
            window.destroy()
            window = None

    def show():
        nonlocal timer, window
        timer = None
        window = tk.Toplevel(widget)
        window.wm_overrideredirect(True)
        window.wm_geometry(f"+{widget.winfo_rootx()}+{widget.winfo_rooty() + widget.winfo_height() + 3}")
        ttk.Label(window, text=text, padding=(8, 5), relief="solid").pack()

    def schedule(_event):
        nonlocal timer
        hide()
        timer = widget.after(650, show)

    widget.bind("<Enter>", schedule, add="+")
    for event in ("<Leave>", "<ButtonPress>", "<Destroy>"):
        widget.bind(event, hide, add="+")


class WorkspacePanes(ttk.Panedwindow):
    """Keep a single center widget mounted while showing or collapsing its side panels."""

    def __init__(self, parent, widths=(255, 275), *, sides=("left", "right")):
        super().__init__(parent, orient="horizontal")
        self.widths = list(widths)
        self.left = ttk.Frame(self, width=widths[0])
        self.center = ttk.Frame(self, width=380)
        self.right = ttk.Frame(self, width=widths[1])
        self.sides = tuple(sides)
        if "left" in self.sides:
            self.add(self.left, weight=0)
        self.add(self.center, weight=1)
        if "right" in self.sides:
            self.add(self.right, weight=0)
        self.bind("<ButtonRelease-1>", self._remember_widths, add="+")
        self.bind("<Map>", self._layout, add="+")
        self.bind("<Configure>", self._resized, add="+")
        self._last_width = 0
        self._placing = False

    def _resized(self, event):
        if event.width != self._last_width:
            self._last_width = event.width
            self._layout()

    def _remember_widths(self, _event=None):
        for index, pane in enumerate((self.left, self.right)):
            if str(pane) in self.panes():
                self.widths[index] = pane.winfo_width()

    def _layout(self, _event=None):
        if self._placing:
            return
        self._placing = True
        def place():
            self._placing = False
            # Keep enough room for the center when a restored wide panel is
            # shown on a smaller monitor.
            width = self.winfo_width()
            visible = self.panes()
            if width <= 1:
                return
            left = str(self.left) in visible
            right = str(self.right) in visible
            left_width = min(self.widths[0], max(100, width - 300 - (108 if right else 0))) if left else 0
            right_width = min(self.widths[1], max(100, width - 300 - left_width)) if right else 0
            if right:
                self.sashpos(len(visible) - 2, width - right_width)
            if left:
                self.sashpos(0, left_width)

        self.after_idle(lambda: self.after_idle(place))

    def toggle(self, side=None):
        panes = self.panes()
        available = tuple(getattr(self, name) for name in self.sides)
        targets = tuple(target for target in ((side,) if side else available) if target in available)
        hide = any(str(target) in panes for target in targets)
        for target in targets:
            if hide and str(target) in self.panes():
                self.forget(target)
            elif not hide and str(target) not in self.panes():
                if target is self.left:
                    self.insert(0, target, weight=0)
                else:
                    self.add(target, weight=0)
        self._layout()


def disclosure(parent, title, **grid_options):
    wrapper = ttk.Frame(parent)
    wrapper.grid(**grid_options)
    wrapper.columnconfigure(0, weight=1)
    content = ttk.Frame(wrapper, padding=(10, 5, 10, 8))
    content.grid(row=1, column=0, sticky="ew")
    content.columnconfigure(1, weight=1)

    def reveal(show=None):
        if show is None:
            show = not bool(content.grid_info())
        if show:
            content.grid()
        else:
            content.grid_remove()
        button.configure(text=f"{'▾' if show else '▸'}  {title}")

    button = ttk.Button(wrapper, command=reveal)
    button.grid(row=0, column=0, sticky="ew")
    content.reveal = reveal
    reveal(False)
    return content
