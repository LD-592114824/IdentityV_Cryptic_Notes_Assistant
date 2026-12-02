"""Keep collected labels, entrance structures and route layouts distinct."""

NIGHTMARE_STRUCTURE_LABELS = tuple(f"nightmare_{index:02d}" for index in range(1, 25)) + ("nightmare_27", "nightmare_28")
NIGHTMARE_AMBIGUOUS_STRUCTURES = ("nightmare_17", "nightmare_18", "nightmare_21", "nightmare_27")
NIGHTMARE_CUSTOM_LAYOUTS = {
    f"nightmare_custom_{index:02d}": f"nightmare_{index + 21:02d}"
    for index in range(1, 6)
}
NIGHTMARE_VARIANT_STRUCTURES = {
    "nightmare_25": "nightmare_23",
    "nightmare_26": "nightmare_21",
}


def nightmare_runtime_label(label: str) -> str:
    """Translate model/collection IDs without relabelling training samples."""
    value = str(label).strip()
    return NIGHTMARE_CUSTOM_LAYOUTS.get(value, value)


def nightmare_structure_label(layout: str) -> str:
    value = nightmare_runtime_label(layout)
    return NIGHTMARE_VARIANT_STRUCTURES.get(value, value)


def nightmare_layouts_for_structure(label: str) -> tuple[str, ...]:
    structure = nightmare_structure_label(label)
    return (structure,) + tuple(
        layout for layout, source in NIGHTMARE_VARIANT_STRUCTURES.items() if source == structure
    )
