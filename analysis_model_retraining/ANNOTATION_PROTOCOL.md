# Six-class annotation protocol

Label every pixel of the leaf with one class. Use `255` only for pixels whose class cannot be defended. Do not convert a generic `damaged` polygon into marginal or lamina damage with a script.

| ID | Name | Human rule |
|---:|---|---|
| 0 | `background` | Uniform white background outside the leaf. |
| 1 | `marginal_damage` | Missing tissue that lies inside an expected contour reconstructed independently of the damaged photograph. White pixels alone are not sufficient. |
| 2 | `lamina_damage` | Tissue loss surrounded by remaining leaf tissue and not open to that expected contour. |
| 3 | `necrotic_damage` | Necrotic tissue. Do not infer its cause from color alone. |
| 4 | `frass_or_dirt` | Visible frass or dirt. Do not label tissue hidden beneath it as missing. |
| 5 | `undamaged_leaf` | Remaining leaf tissue without annotated damage. |

Draw undamaged tissue first, then necrosis, lamina damage, marginal damage, and frass/dirt. A later class overwrites an earlier class where polygons overlap.

A training run stays blocked until each of classes 1–5 occurs in independent plant or session groups in train, validation, and test. Synthetic Flavia marks are labeled `frass_origin: synthetic` or `necrosis_origin: synthetic` and do not satisfy this human requirement.

The 30 *Mimosa pudica* images remain a locked external benchmark. Thirteen of them still need a JSON annotation before that benchmark can be scored.
