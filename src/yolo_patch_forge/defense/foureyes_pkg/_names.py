"""Public bundle names and frozen Forge checkpoint identifiers."""

SOURCE_TIERS = {
    "foureyes_v1": "v13_fable",
    "foureyes_flash_v1": "v13_opus",
    "foureyes_nano_v1": "v6_haiku",
}
MODEL_NAMES = {tier: name for name, tier in SOURCE_TIERS.items()}
MODEL_NAMES.update(v8_fable="foureyes_v1", v6_opus="foureyes_flash_v1")


def source_tier(name):
    return SOURCE_TIERS.get(name, name)
