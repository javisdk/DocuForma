"""Exportación de Word con fotografías seleccionadas sin duplicados visuales."""

from docx import Document

from clasificar_fotos import collect_slots, insert_picture
from fotos_unicas import visual_identities


def export(args, photos, picks, masked=False, identities=None):
    if identities is None:
        identities = visual_identities({pick["archivo"]: photos[pick["archivo"]][0] for pick in picks})
    selected = [identities[pick["archivo"]] for pick in picks]
    if len(set(selected)) != len(selected):
        raise ValueError("La selección contiene una fotografía repetida.")
    doc = Document(args.plantilla)
    slots = {slot.number: slot for slot in collect_slots(doc)}
    for pick in picks:
        insert_picture(
            slots[pick["recuadro"]],
            photos[pick["archivo"]][0],
            mask=masked,
            classification_text=pick.get("texto_clasificacion"),
        )
    dest = args.mascara if masked else args.salida
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + ".tmp")
    doc.save(temp)
    temp.replace(dest)
