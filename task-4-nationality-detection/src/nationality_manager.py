"""Output rules. Nationality comes ONLY from the user, never from the image."""

AFRICAN = """Algeria Angola Benin Botswana Burkina_Faso Burundi Cabo_Verde Cameroon
Central_African_Republic Chad Comoros Democratic_Republic_of_the_Congo Republic_of_the_Congo
Côte_d'Ivoire Djibouti Egypt Equatorial_Guinea Eritrea Eswatini Ethiopia Gabon Gambia Ghana
Guinea Guinea-Bissau Kenya Lesotho Liberia Libya Madagascar Malawi Mali Mauritania Mauritius
Morocco Mozambique Namibia Niger Nigeria Rwanda Sao_Tome_and_Principe Senegal Seychelles
Sierra_Leone Somalia South_Africa South_Sudan Sudan Tanzania Togo Tunisia Uganda Zambia
Zimbabwe""".split()
AFRICAN = [c.replace("_", " ") for c in AFRICAN]
REGIONS = ["North Africa", "West Africa", "East Africa", "Central Africa", "Southern Africa"]
OTHERS = ["Australia", "Brazil", "Canada", "China", "France", "Germany", "Japan", "United Kingdom"]
CHOICES = ["India", "United States"] + AFRICAN + REGIONS + OTHERS

ALIASES = {
    "indian": "India", "bharat": "India", "usa": "United States", "us": "United States",
    "united states of america": "United States", "america": "United States", "american": "United States",
    "ivory coast": "Côte d'Ivoire", "cote d'ivoire": "Côte d'Ivoire", "cape verde": "Cabo Verde",
    "swaziland": "Eswatini", "drc": "Democratic Republic of the Congo", "dr congo": "Democratic Republic of the Congo",
    "congo": "Republic of the Congo", "the gambia": "Gambia", "kenyan": "Kenya", "nigerian": "Nigeria",
}


def normalise(text):
    cleaned = " ".join(text.replace(".", "").replace("’", "'").split())
    key = cleaned.casefold()
    if not key:
        raise ValueError("Please select or type a nationality.")
    if key in ("africa", "african"):
        raise ValueError("Africa is a continent, not a nationality. Choose a specific country or region.")
    if key in ALIASES:
        return ALIASES[key]
    return next((c for c in CHOICES if c.casefold() == key), cleaned.title())


def fields_for(text):
    """Return (clean name, set of fields to show)."""
    name = normalise(text)
    if name == "India":
        return name, {"age", "emotion", "dress"}
    if name == "United States":
        return name, {"age", "emotion"}
    if name in AFRICAN or name in REGIONS:
        return name, {"emotion", "dress"}
    return name, {"emotion"}
