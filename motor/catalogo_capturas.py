"""Etiquetas definidas por el usuario."""

import unicodedata


def key(text):
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def canonical_info(label, detail=""):
    # Ninguna etiqueta impone metadatos sobre los aportados por el usuario.
    return None


def slot_order(label, detail=""):
    return key(label), key(detail)


def compact_fields(title, detail="", guidance=""):
    return title.strip(), detail.strip(), guidance.strip()


def class_label(title, detail=""):
    title = " ".join(title.split())
    detail = " ".join(detail.split())
    if detail and key(title) != key(detail) and not key(title).endswith(" " + key(detail)):
        title += " " + (detail if detail.isupper() else detail[:1].lower() + detail[1:])
    return title.strip()


def stored_class_label(label):
    return class_label(label)
