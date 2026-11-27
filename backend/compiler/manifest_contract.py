"""Re-export of pure-stdlib `ShotManifestContract` from `backend.ber.manifest_contract`."""

from backend.ber.manifest_contract import (
    ALLOWED_CHARACTER_KEYS,
    ALLOWED_EQUIPPED_KEYS,
    ALLOWED_MANIFEST_KEYS,
    REQUIRED_CHARACTER_KEYS,
    REQUIRED_MANIFEST_KEYS,
    CompiledActionDict,
    CompiledCharacterDict,
    CompiledEquippedPropDict,
    ManifestContractError,
    ShotManifestContract,
    ThreatEnvelopeDict,
    assert_valid_shot_manifest,
    validate_shot_manifest_contract,
)

__all__ = [
    "ALLOWED_CHARACTER_KEYS",
    "ALLOWED_EQUIPPED_KEYS",
    "ALLOWED_MANIFEST_KEYS",
    "REQUIRED_CHARACTER_KEYS",
    "REQUIRED_MANIFEST_KEYS",
    "CompiledActionDict",
    "CompiledCharacterDict",
    "CompiledEquippedPropDict",
    "ManifestContractError",
    "ShotManifestContract",
    "ThreatEnvelopeDict",
    "assert_valid_shot_manifest",
    "validate_shot_manifest_contract",
]
