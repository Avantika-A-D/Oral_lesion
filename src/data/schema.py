"""Single source of truth for the manifest schema."""
MANIFEST_COLUMNS = [
    "image_id",       # unique, stable id: <source>__<relative path stem>
    "path",           # path to image file (as given at ingest time)
    "patient_id",     # namespaced: <source>__<pid>
    "group_quality",  # "real" | "per_image_proxy"
    "label",          # one of cfg["classes"]
    "modality",       # histopathology | clinical_photo
    "source_dataset",
    "magnification",  # 100x | 400x | unknown
]
VALIDATED_EXTRA = ["width", "height", "mode", "sha256"]
SPLIT_COLUMN = "split"  # train | val | test
