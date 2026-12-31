"""Build the citation from the installed version and bundled CFF metadata."""

from pathlib import Path

import yaml


def installed_citation(root: Path) -> tuple[str, str]:
    version = (root / "VERSION").read_text(encoding="utf-8").strip()
    try:
        metadata = yaml.safe_load((root / "CITATION.cff").read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError("Invalid CITATION.cff") from exc
    if not version or not isinstance(metadata, dict):
        raise ValueError("Missing version or citation metadata")
    title = metadata["title"]
    authors = " and ".join(
        f"{author['family-names']}, {author['given-names']}" for author in metadata["authors"]
    )
    url = metadata["repository-code"]
    fields = {"author": authors, "title": title, "version": version, "url": url}
    year = None
    # Only use release-specific metadata when it describes this installation.
    if str(metadata.get("version")) == version:
        released = metadata.get("date-released")
        if released:
            year = str(released)[:4]
            fields["year"] = year
        doi = metadata.get("doi") or next((
            item["value"] for item in metadata.get("identifiers", [])
            if item.get("type") == "doi" and item.get("description", "").lower().startswith("this version")
        ), None)
        if doi:
            fields["doi"] = doi
            url = f"https://doi.org/{doi}"

    date = f" ({year})" if year else ""
    attribution = (authors + date).rstrip(".")
    citation = f"{attribution}. {title} (Version {version}) [Computer software]. {url}"
    entry = ",\n".join(f"  {key} = {{{value}}}" for key, value in fields.items())
    return citation, f"@software{{herbivora-{version},\n{entry}\n}}"
