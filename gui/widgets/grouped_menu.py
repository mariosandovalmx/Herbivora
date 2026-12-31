"""Category headings inside a CustomTkinter dropdown."""
from __future__ import annotations


def group_dropdown(widget, groups: dict[str, list[str]]) -> None:
    """Show the values of a CTkComboBox or CTkOptionMenu under headings.

    ``groups`` maps a heading to its values. Headings cannot be selected, and a
    group without current values is hidden. The widget values stay unchanged.
    """
    menu = widget._dropdown_menu
    open_menu = menu.open

    def fill():
        menu.delete(0, "end")
        family, size = menu._apply_font_scaling(menu._font)[:2]
        color = menu._apply_appearance_mode(("#1f6aa5", "#5dade2"))
        for title, members in groups.items():
            values = [value for value in members if value in menu._values]
            if not values:
                continue
            if menu.index("end") is not None:
                menu.add_separator()
            menu.add_command(label=title, state="disabled", font=(family, size, "bold"))
            for value in values:
                menu.add_command(label=f"    {value}".ljust(menu._min_character_width),
                                 command=lambda v=value: menu._button_callback(v))
        menu.tk.call(menu._w, "configure", "-disabledforeground", color)

    def open_grouped(x, y):
        fill()  # Follow the current theme and font scaling.
        open_menu(x, y)

    menu._add_menu_commands = fill
    menu.open = open_grouped
    fill()
