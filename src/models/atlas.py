"""Atlas data model — loads CCF NRRD volumes and ontology."""

import json
import numpy as np
import nrrd
from pathlib import Path
from typing import Dict, Optional, Tuple


class Atlas:
    """Allen Brain Atlas CCF data."""

    def __init__(self, resolution_um: float = 25.0):
        self.resolution_um = resolution_um
        self.templates: Dict[str, np.ndarray] = {}   # name -> (Z,Y,X)
        self._active_template_name: str = ""         # key into templates
        self.annotation: Optional[np.ndarray] = None  # (Z, Y, X) uint32
        self.ontology: Dict[int, dict] = {}
        # High-res annotation (10 µm) — loaded on demand, not kept in memory
        self.annotation_hires_path: Optional[Path] = None
        self.annotation_hires_resolution_um: float = 10.0

    # --- active template property ---
    @property
    def template(self) -> Optional[np.ndarray]:
        """Currently selected template volume."""
        return self.templates.get(self._active_template_name)

    @template.setter
    def template(self, value):
        # kept for backward-compat; stores under current name
        if value is None:
            return
        name = self._active_template_name or "default"
        self.templates[name] = value

    @property
    def active_template_name(self) -> str:
        return self._active_template_name

    def set_active_template(self, name: str):
        if name in self.templates:
            self._active_template_name = name

    @property
    def template_names(self) -> list:
        return list(self.templates.keys())

    # ------------------------------------------------------------------
    def load_template(self, path: Path, name: str = "nissl"):
        data, _ = nrrd.read(str(path))
        vol = data[:, ::-1, :]  # flip Y
        self.templates[name] = vol
        if not self._active_template_name:
            self._active_template_name = name
        print(f"[Atlas] template '{name}': {vol.shape}")

    def load_annotation(self, path: Path):
        data, _ = nrrd.read(str(path))
        self.annotation = data[:, ::-1, :]
        print(f"[Atlas] annotation: {self.annotation.shape}")

    def load_ontology(self, path: Path):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if "msg" in raw and isinstance(raw["msg"], list):
            for s in raw["msg"]:
                if "id" in s:
                    self.ontology[int(s["id"])] = {
                        "name": s.get("name", "Unknown"),
                        "acronym": s.get("acronym", "???"),
                        "color": s.get("color_hex_triplet", "FFFFFF"),
                        "parent_id": s.get("parent_structure_id"),
                    }
        else:
            self._parse_tree(raw)
        print(f"[Atlas] ontology: {len(self.ontology)} regions")

    def _parse_tree(self, node, parent_id=None):
        if "id" not in node:
            return
        nid = int(node["id"])
        self.ontology[nid] = {
            "name": node.get("name", "Unknown"),
            "acronym": node.get("acronym", "???"),
            "color": node.get("color_hex_triplet", "FFFFFF"),
            "parent_id": parent_id,
        }
        for child in node.get("children", []):
            self._parse_tree(child, parent_id=nid)

    def load_annotation_hires(self) -> Optional[np.ndarray]:
        """Load high-res annotation on demand. Returns the volume or None.

        The caller is responsible for releasing the returned array when done
        (simply let it go out of scope / del it).
        """
        if self.annotation_hires_path is None or not self.annotation_hires_path.exists():
            return None
        print(f"[Atlas] loading hi-res annotation: {self.annotation_hires_path} ...")
        data, _ = nrrd.read(str(self.annotation_hires_path))
        vol = data[:, ::-1, :]
        print(f"[Atlas] hi-res annotation loaded: {vol.shape} "
              f"({vol.nbytes / 1e9:.1f} GB)")
        return vol

    # ------------------------------------------------------------------
    def region_name(self, rid: int) -> str:
        return self.ontology.get(rid, {}).get("name", f"ID:{rid}")

    def region_acronym(self, rid: int) -> str:
        return self.ontology.get(rid, {}).get("acronym", "???")

    def region_color(self, rid: int) -> Tuple[int, int, int]:
        """Return (R, G, B) 0-255."""
        hex_str = self.ontology.get(rid, {}).get("color", "FFFFFF")
        try:
            r = int(hex_str[0:2], 16)
            g = int(hex_str[2:4], 16)
            b = int(hex_str[4:6], 16)
        except (ValueError, IndexError):
            r, g, b = 255, 255, 255
        return (r, g, b)

    def get_children_ids(self, rid: int) -> list:
        """Get all descendant region IDs (inclusive)."""
        result = [rid]
        for k, v in self.ontology.items():
            if v.get("parent_id") == rid:
                result.extend(self.get_children_ids(k))
        return result

    @property
    def shape(self) -> Tuple[int, int, int]:
        if self.template is not None:
            return self.template.shape
        return (0, 0, 0)
