"""Natural-looking default colours for the materials people use most."""

MATERIAL_COLORS = {
    "Silicon (Si)": "#b0b0b0",
    "Polysilicon": "#858c9c",
    "Glass": "#bfe3ea",
    "Fused Silica": "#a9d6e5",
    "Quartz": "#cfe8dd",
    "Sapphire": "#5c7fd6",
    "Silicon Dioxide (SiO2)": "#79aee6",
    "Silicon Nitride (Si3N4)": "#3f9c93",
    "Aluminum": "#d3dbe4",
    "Gold": "#d4af37",
    "Chromium": "#6f8fa8",
    "Titanium": "#74798a",
    "Nickel": "#a3977f",
    "Copper": "#c8703a",
    "Platinum": "#9ca9bf",
    "Tungsten": "#4d5463",
    "Silicon Carbide (SiC)": "#5d8068",
    "Aluminum Nitride (AlN)": "#a8bf8a",
    "Titanium Nitride (TiN)": "#a8772f",
    "Photoresist": "#c37ad9",
}

CATEGORY_COLORS = {
    "Substrates": "#b0b0b0",
    "Dielectrics": "#79aee6",
    "Polymers": "#64b58a",
    "Photoresists": "#c37ad9",
    "Metals": "#d4af37",
    "Ceramics": "#9a8f7a",
    "Solvents": "#8bc6ff",
    "Developers": "#7fc6a4",
    "Etchants": "#f08f5f",
}


def natural_color(material: str, category: str = "") -> str:
    """The usual colour of a material, or of its category."""
    return MATERIAL_COLORS.get(material) or CATEGORY_COLORS.get(category, "#cccccc")


__all__ = ["CATEGORY_COLORS", "MATERIAL_COLORS", "natural_color"]
