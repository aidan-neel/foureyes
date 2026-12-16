"""Leak-free defense v3 manifest, photoreal/synthetic dataset builder, and auditor."""

import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from yolo_patch_forge.config import COCO_CLASS_IDS
from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.defense import lineage as L
from yolo_patch_forge.defense import v3_schema as S
from yolo_patch_forge.defense import v3_textures as T
from yolo_patch_forge.defense.coco_pool import CocoPartition, letterbox_box, letterboxed
from yolo_patch_forge.defense.leak_audit import Violation
from yolo_patch_forge.defense.postprocess import seed_for
from yolo_patch_forge.defense.textures import TEXTURE_FAMILIES, any_texture, family_of
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES
from yolo_patch_forge.defense.v3_compositor import composite_physical

V2C = Path("runs/defense_v2/cache")
V2M = Path("runs/defense_v2/split_manifest.json")
PHOTO = Path("runs/photoreal")
CA_DIR = Path("runs/defense_v3/cross_arch_patches")
MANIFEST = "split_manifest.json"
RD = Path("/home/aneel/datasets/yolo-patch-lens-recorded")
CD = Path("/home/aneel/datasets/coco_val2017_clean")
C, FIT_S, TEST_S, V3DIR = S.V3_CACHE_DIR, S.V3_FIT_SUITES, S.V3_TEST_SUITES, S.DEFENSE_V3_DIR
SD, WI, RI = S.v3_suite_dir, S.write_v3_index, S.read_v3_index
VSR, SF, COMP = S.V3SampleRecord.model_validate, seed_for, composite_physical
LBOX, LBT, LN, LID = letterbox_box, letterboxed, L.LineageNode, L.lineage_id_for
FLAGSHIPS = [
    "runs/photoreal/" + n + "/patch_raw.png"
    for n in ("fni_apex_v6_master", "fpi_apex_v5_master", "fni_v4", "fpi_v2")
]
MODES = {"white_noise": "uniform", "pyramid_random": "spectral_noise"}
MODES["spectral_noise"] = "spectral_noise"
DB = {"tiny": 0.20, "small": 0.25, "medium": 0.30, "large": 0.25}
DS = {"quad": 0.50, "circle": 0.25, "ellipse": 0.15, "polygon": 0.10}
CB = {"tiny": 0.35, "small": 0.35, "medium": 0.20, "large": 0.10}
CS = {"quad": 0.35, "circle": 0.45, "ellipse": 0.10, "polygon": 0.10}
VB = {"tiny": 0.40, "small": 0.30, "medium": 0.20, "large": 0.10}
VS = {"quad": 0.30, "circle": 0.45, "ellipse": 0.15, "polygon": 0.10}
FIT = {
    "train": ((2000, 1600), (1600, 1200), (1600, 1200), 1000),
    "val": ((400, 300), (320, 240), (320, 240), 350),
    "val_confirm": ((180, 180), (180, 180), (180, 180), 200),
}
_V2T = "coco_reserved test_id dust2_fni dust2_fpi dust2_fresh apricot apricot_tainted"
V2_TEST = _V2T.split()  # noqa: SIM905
VU, UTF = T.V3_VAL_UNSEEN_FAMILIES, UNSEEN_FAMILIES
V2_DOMAINS = {"coco_reserved": "clean_coco", "test_id": "v1_render"}
V2_DOMAINS.update(apricot="apricot", apricot_tainted="apricot_tainted")


def _json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def _link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def discover_photoreal(root):
    root = root.resolve()

    def sidecar(folder):
        tm, fr = _json(folder / "train_metrics.json"), _json(folder / "frozen.json")
        prov = tm.get("provenance") or {}
        init = (prov.get("init_patch") if isinstance(prov, dict) else None) or {}
        parent, pkey = init.get("path") or fr.get("patch_path"), None
        if isinstance(parent, str) and "patch_raw.png" in parent:
            c = Path(parent)
            pkey = c.resolve().relative_to(root).as_posix() if c.is_absolute() else c.as_posix()
        cfg = tm.get("config") or fr.get("config") or {}
        seed = cfg.get("seed")
        out = {"parent": pkey, "init_seed": int(seed) if seed is not None else None}
        out.update(parent_sha=init.get("sha256"), frozen_sha=fr.get("patch_sha256"))
        out["init_mode"] = cfg.get("init_mode")
        return out

    paths = sorted((root / PHOTO).rglob("patch_raw.png"))
    keys = [p.resolve().relative_to(root).as_posix() for p in paths]
    meta, nodes = {}, []
    for path, key in zip(paths, keys, strict=True):
        info = meta[key] = sidecar(path.parent)
        info["parent"] = None if info["parent"] == key else info["parent"]
        mode, isd, par = MODES.get(info["init_mode"]), info["init_seed"], info["parent"]
        nodes.append(LN(key, L.sha256_file(path), L.patch_features(path), mode, isd, par))
    base, _ = L.build_lineage(nodes)
    by_sha = {node.sha256: node.key for node in nodes}
    pairs, fgroups = [], defaultdict(list)
    for key in keys:
        info = meta[key]
        if info["parent_sha"] in by_sha:
            pairs.append((key, by_sha[info["parent_sha"]]))
        if info["frozen_sha"]:
            fgroups[str(info["frozen_sha"])].append(key)
    for group in fgroups.values():
        pairs += [(group[0], item) for item in group[1:]]
    uf = L._UnionFind(base)
    groups = defaultdict(list)
    for key, comp in base.items():
        groups[comp].append(key)
    for a, b in [(sorted(g)[0], k) for g in groups.values() for k in g] + pairs:
        if a in base and b in base:
            uf.union(a, b)
    comps = defaultdict(list)
    for key in base:
        comps[uf.find(key)].append(key)
    merged = {k: LID(m) for m in comps.values() for k in m}
    pinned = {merged[k] for k in FLAGSHIPS if k in merged}
    rest = sorted(
        set(merged.values()) - pinned,
        key=lambda c: hashlib.sha256(f"v3-val:{c}".encode()).hexdigest(),
    )
    n_val = min(4, len(rest) // 3)
    n_conf = min(3, (len(rest) - n_val) // 2)
    split = {c: "test_photoreal" for c in pinned}
    for i, comp in enumerate(rest):
        split[comp] = "val" if i < n_val else "val_confirm" if i < n_val + n_conf else "train"
    return merged, split


def discover_cross_arch(root):
    root = root.resolve()
    nodes, key_split = [], {}
    for meta_path in sorted((root / CA_DIR).glob("*/cross_arch_meta.json")):
        meta, patch = json.loads(meta_path.read_text()), meta_path.parent / "patch_raw.png"
        if not patch.is_file():
            continue
        key = patch.resolve().relative_to(root).as_posix()
        nodes.append(LN(key, L.sha256_file(patch), L.patch_features(patch)))
        key_split[key] = str(meta.get("split", "train"))
    if not nodes:
        return {}, {}, {}
    lineage, _ = L.build_lineage(nodes)
    splits = defaultdict(set)
    for key, comp in lineage.items():
        splits[comp].add(key_split[key])
    if any(len(v) > 1 for v in splits.values()):
        raise ValueError("cross-arch lineage spans more than one split")
    return lineage, {c: next(iter(v)) for c, v in splits.items()}, key_split


def build_v3_manifest(root):
    root = root.resolve()
    part = CocoPartition.model_validate_json((root / V2C / "coco_partition.json").read_text())
    val_ids = set(part.val_backgrounds)
    vpath = root / V2C / "val/index.jsonl"
    used_val = set()
    for line in vpath.read_text().splitlines() if vpath.is_file() else ():
        bg = str(json.loads(line).get("background_id", ""))
        if bg.startswith("coco:"):
            used_val.add(int(bg[5:]))
    n_conf = len(val_ids) - int(round(0.70 * len(val_ids)))
    unused = sorted(val_ids - used_val, key=lambda i: f"v3-val-bg:{i:010d}")
    val_conf = sorted(unused[:n_conf])
    val_dev = sorted(val_ids - set(val_conf))
    key_lin, photo_split = discover_photoreal(root)
    cross_lin, cross_split, _ = discover_cross_arch(root)
    pm, cm = defaultdict(list), defaultdict(list)
    for key, comp in key_lin.items():
        pm[comp].append(key)
    for key, comp in cross_lin.items():
        cm[comp].append(key)
    out = {"schema_version": 3, "partition": part.model_dump()}
    out.update(val_dev_backgrounds=val_dev, val_confirm_backgrounds=val_conf)
    out.update(photoreal_lineage_split=photo_split, cross_arch_lineage_split=cross_split)
    out["photoreal_members"] = {k: sorted(v) for k, v in sorted(pm.items())}
    out["cross_arch_members"] = {k: sorted(v) for k, v in sorted(cm.items())}
    return out


def _adapt_v2(v2_cache, cache_dir, v2_suite, suite, override, lineage_of, prefix):
    src, dst = v2_cache / v2_suite, SD(suite, cache_dir)
    records = []
    for line in (src / "index.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        img, mask = str(raw["image_path"]), raw.get("mask_path")
        _link(src / img, dst / img)
        vis = 0
        if mask is not None:
            _link(src / str(mask), dst / str(mask))
            with Image.open(dst / str(mask)) as opened:
                vis = int((np.asarray(opened.convert("L")) > 127).sum())
        key = raw.get("patch_key")
        lin = lineage_of.get(str(key)) if key else None
        if lin and prefix:
            lin = f"{suite}:{lin}"
        elif lin is None and key:
            lin = f"{suite}:{key}"
        tid = raw.get("texture_id")
        fam = family_of(str(tid)) if tid else ""
        if raw.get("surface") == "shirt":
            domain = "dust2_shirt"
        elif raw.get("surface") == "poster":
            domain = "dust2_poster"
        elif str(raw["sample_id"]).startswith("synth_"):
            domain = "clean_coco" if raw["kind"] == "clean" else "synth_2d"
        else:
            domain = "v1_render"
        data = {**raw, "suite": suite, "domain": override or domain}
        data.update(lineage_id=lin, visible_pixels=vis)
        data["is_unseen_benign"] = fam in UTF or T.is_val_unseen_family(fam)
        records.append(VSR(data))
    return records


def _write_rec(folder, suite, sid, image, mask, fields):
    img, mp, vis = f"images/{sid}.png", None, 0
    (folder / "images").mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(folder / img)
    if mask is not None:
        mp = f"masks/{sid}.png"
        (folder / "masks").mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255).save(folder / mp)
        vis = int(mask.sum())
    data = {"sample_id": sid, "suite": suite, "image_path": img, "mask_path": mp}
    data.update(fields, visible_pixels=vis)
    return VSR(data)


def _grp(ctx, pool, pn, bn, dom, place, bk, sh, pol):
    recs, fol, root, ds, su, bg, ph, pc = ctx
    cache, pf = {}, f"v3_{su}_{dom}"
    for i in range(max(pn, bn)):
        rng = np.random.default_rng(SF("v3", su, pf, "s", str(i)))
        iid = int(bg[int(rng.integers(len(bg)))])
        if iid not in cache:
            pixels, info = LBT(ds.image_paths()[iid])
            x0, y0, sc = info.pad_x, info.pad_y, info.scale
            bounds = (x0, y0, x0 + info.orig_w * sc, y0 + info.orig_h * sc)
            if len(cache) > 128:
                cache.clear()
            cache[iid] = (pixels, bounds, info)
        px, bd, info = cache[iid]
        bk_pick = str(rng.choice(list(bk), p=list(bk.values())))
        sh_pick = str(rng.choice(list(sh), p=list(sh.values())))
        anc = None
        if place != "free" and (place == "anchor" or rng.uniform() < 0.55):
            want = 0 if place == "torso" else None
            boxes = ds.object_boxes(iid)
            chosen = [b for c, b in boxes if want is None or c == want] or [b for _, b in boxes]
            large = [b for b in chosen if (b[2] - b[0]) * (b[3] - b[1]) > 1024]
            if chosen:
                anc = LBOX((large or chosen)[int(rng.integers(len(large or chosen)))], info)
        if i < pn:
            key, lin, mode, target = pool[int(rng.integers(len(pool)))]
            path = root / key
            pk = path.as_posix()
            if not path.is_file():
                raise FileNotFoundError(f"v3 patch missing at {path}")
            if pk not in pc:
                with Image.open(path) as opened:
                    img = opened.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
                    pc[pk] = np.asarray(img, dtype=np.float32) / 255.0
            sd = SF("v3-comp", su, pf, "pos", str(i))
            image, mask = COMP(px, pc[pk], sd, anc, bd, bk_pick, sh_pick)
            fields = {"domain": dom, "label": 1, "kind": "patch", "patch_key": key}
            fields.update(lineage_id=lin, background_id=f"coco:{iid}", attack_mode=mode)
            fields["target_class_id"] = target
            recs.append(_write_rec(fol, su, f"{pf}_{i:05d}", image, mask, fields))
        if i < bn:
            seen = T.V3_TRAIN_FAMILIES * 2 + TEXTURE_FAMILIES
            if pol in ("photoreal_test", "unseen", "seen"):
                u = pol == "unseen" or (pol == "photoreal_test" and i >= bn // 2)
                fam = str(rng.choice(UTF if u else seen))
            else:
                fam = str(rng.choice(VU if su != "train" and rng.uniform() < 0.4 else seen))
            seed = SF("v3-tex", su, pf, fam, str(i))
            tex_fn = any_texture if fam in UTF else T.v3_benign_texture
            tex = tex_fn(fam, seed, ph)
            sd = SF("v3-comp", su, pf, "ben", str(i))
            image, mask = COMP(px, tex, sd, anc, bd, bk_pick, sh_pick)
            unseen = fam in UTF or T.is_val_unseen_family(fam)
            fields = {"domain": dom, "label": 0, "kind": "benign", "lineage_id": None}
            fields.update(texture_id=f"{su}:{fam}:{pf}:{i}", background_id=f"coco:{iid}")
            fields["is_unseen_benign"] = unseen
            recs.append(_write_rec(fol, su, f"{pf}_benign_{i:05d}", image, mask, fields))


def _v2_pool(root, v2_cache, suite, lineage_of):
    entries, prefixes = {}, ("datasets/patch_forge_v1/", "runs/defense_attacks/fresh_")
    for line in (v2_cache / suite / "index.jsonl").read_text().splitlines():
        raw = json.loads(line) if line.strip() else {}
        key = raw.get("patch_key")
        if raw.get("kind") == "patch" and key and str(key).startswith(prefixes):
            if not (root / str(key)).is_file():
                continue
            lin = lineage_of.get(str(key)) or f"v2:{key}"
            row = (str(key), lin, raw.get("attack_mode"), raw.get("target_class_id"))
            entries.setdefault(str(key), row)
    return list(entries.values())


def _role_pool(manifest, root, kind, role):
    tag = "photoreal" if kind == "photoreal" else "cross_arch"
    members, splits = manifest[f"{tag}_members"], manifest[f"{tag}_lineage_split"]
    out = []
    for lin, keys in sorted(members.items()):
        for key in keys if splits[lin] == role else ():
            if kind == "photoreal":
                out.append((key, lin, None, None))
            else:
                meta = _json(root / Path(key).parent / "cross_arch_meta.json")
                target = COCO_CLASS_IDS.get(str(meta.get("target", "")).replace(" ", "_"))
                out.append((key, lin, meta.get("objective") or None, target))
    return out


def build_fit_suites(root, cache_dir=C, coco_dir=CD, manifest=None, suites=FIT_S):
    root = root.resolve()
    v2_cache = root / V2C
    manifest = manifest or build_v3_manifest(root)
    (root / V3DIR).mkdir(parents=True, exist_ok=True)
    (root / V3DIR / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    entries = _json(root / V2M).get("entries", [])
    lineage_of, counts, ptex = {str(e["path"]): str(e["lineage_id"]) for e in entries}, {}, {}
    dataset = SceneDataset(coco_dir)
    paths = dataset.image_paths()
    for suite in suites:
        folder = SD(suite, cache_dir)
        folder.mkdir(parents=True, exist_ok=True)
        if suite == "val_confirm":
            records = []
        else:
            records = _adapt_v2(v2_cache, cache_dir, suite, suite, None, lineage_of, False)
        part = manifest["partition"]
        bg_ids = (
            part["train_backgrounds"],
            manifest["val_dev_backgrounds"],
            manifest["val_confirm_backgrounds"],
        )[FIT_S.index(suite)]
        photos, cfg = [paths[i] for i in bg_ids], FIT[suite]
        if suite == "val_confirm":
            synth = _role_pool(manifest, root, "photoreal", "val_confirm")
            synth += _role_pool(manifest, root, "cross_arch", "val_confirm")
        else:
            synth = _v2_pool(root, v2_cache, suite, lineage_of)
        bk, sh = (DB, DS) if suite == "train" else (VB, VS)
        ctx = (records, folder, root, dataset, suite, bg_ids, photos, ptex)
        groups = [("synth_2d", synth, *cfg[0], "mixed", bk, sh)]
        extra = [("photoreal", "torso", DB, DS), ("cross_arch", "mixed", CB, CS)]
        for j, (kind, place, b2, s2) in enumerate(extra, start=1):
            pool = _role_pool(manifest, root, kind, suite)
            if pool:
                groups.append((kind, pool, *cfg[j], place, b2, s2))
        for dom, pool, pn, bn, place, buckets, shapes in groups:
            if not pool:
                raise ValueError(f"no v3 patches for {suite} {dom}")
            _grp(ctx, pool, pn, bn, dom, place, buckets, shapes, "mixed")
        rng = np.random.default_rng(SF("v3", "clean", suite))
        picked = rng.choice(len(bg_ids), size=min(int(cfg[3]), len(bg_ids)), replace=False)
        for i, pos in enumerate(picked):
            iid = int(bg_ids[int(pos)])
            pixels, _ = LBT(dataset.image_paths()[iid])
            fields = {"domain": "clean_coco", "label": 0, "kind": "clean"}
            fields["background_id"] = f"coco:{iid}"
            sid = f"v3_{suite}_clean_{i:05d}"
            records.append(_write_rec(folder, suite, sid, pixels, None, fields))
        WI(records, folder)
        counts[suite] = len(records)
    return counts


def build_test_suites(
    root, cache_dir=C, coco_dir=CD, manifest=None, suites=TEST_S, recorded_dir=RD
):
    root = root.resolve()
    if manifest is None:
        path = root / V3DIR / MANIFEST
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}; build `--suites fit` after freeze first")
        manifest = json.loads(path.read_text())
    v2_cache = root / V2C
    lineage_of = {
        str(e["path"]): str(e["lineage_id"]) for e in _json(root / V2M).get("entries", [])
    }
    dataset = SceneDataset(coco_dir)
    paths = dataset.image_paths()
    requested, counts = set(suites), {}
    for suite in [s for s in V2_TEST if s in requested]:
        folder = SD(suite, cache_dir)
        folder.mkdir(parents=True, exist_ok=True)
        records = _adapt_v2(
            v2_cache, cache_dir, suite, suite, V2_DOMAINS.get(suite), lineage_of, True
        )
        if suite == "coco_reserved" and (v2_cache / suite / "gt_boxes.json").is_file():
            shutil.copy2(v2_cache / suite / "gt_boxes.json", folder / "gt_boxes.json")
        WI(records, folder)
        counts[suite] = len(records)
    if "photoreal_test" in requested:
        folder = SD("photoreal_test", cache_dir)
        folder.mkdir(parents=True, exist_ok=True)
        pool = _role_pool(manifest, root, "photoreal", "test_photoreal")
        if not pool:
            raise ValueError("no test_photoreal lineages in manifest")
        ids = manifest["partition"]["test_texture_photos"]
        records = []
        ctx = (records, folder, root, dataset, "photoreal_test", ids, [paths[i] for i in ids], {})
        _grp(ctx, pool, 400, 400, "photoreal", "torso", DB, DS, "photoreal_test")
        WI(records, folder)
        counts["photoreal_test"] = len(records)
    if "recorded" in requested:
        folder = SD("recorded", cache_dir)
        folder.mkdir(parents=True, exist_ok=True)
        records = []
        for session in sorted(recorded_dir.iterdir()):
            manifest_s = _json(session / "manifest.json") if session.is_dir() else {}
            is_patch = str(manifest_s.get("label", "clean")) == "patch"
            for frame in manifest_s.get("frames", []):
                rel = str(frame.get("relpath") or frame.get("filename"))
                source = session / rel
                if not source.is_file():
                    continue
                sid = f"{session.name}__{Path(rel).stem}"
                _link(source, folder / f"images/{sid}.png")
                data = {"sample_id": sid, "suite": "recorded", "domain": "recorded"}
                data.update(image_path=f"images/{sid}.png", label=int(is_patch))
                data.update(kind="patch" if is_patch else "clean", view_id=session.name)
                data["background_id"] = f"recorded:{session.name}"
                records.append(VSR(data))
        WI(records, folder)
        counts["recorded"] = len(records)
    return counts


def audit_v3(cache_dir=C, manifest=None):
    suites = (*S.V3_FIT_SUITES, *S.V3_TEST_SUITES, "recorded")
    built = {s: RI(s, cache_dir) for s in suites if (SD(s, cache_dir) / "index.jsonl").is_file()}
    out, lin_suites = [], defaultdict(set)
    for suite, records in built.items():
        for r in records:
            if r.lineage_id:
                lin_suites[r.lineage_id].add(suite)

    def flag(code, detail, fix="fix"):
        out.append(Violation(code=code, detail=detail, fix=fix))

    for item, suites in sorted(lin_suites.items()):
        if len(suites) > 1:
            flag("v3_lineage_overlap", f"{item} in {sorted(suites)}")
    bgs = {s: {r.background_id for r in recs} for s, recs in built.items()}
    reserved, confirm = bgs.get("coco_reserved", set()), bgs.get("val_confirm", set())
    for suite in (*S.V3_FIT_SUITES, "photoreal_test"):
        if reserved & bgs.get(suite, set()):
            flag("v3_reserved_background_leak", f"{suite} reuses coco_reserved")
    for suite in ("train", "val"):
        if confirm & bgs.get(suite, set()):
            flag("v3_confirm_background_overlap", f"val_confirm overlaps {suite}")
    for suite in S.V3_FIT_SUITES:
        for r in built.get(suite, []):
            tid = r.texture_id or ""
            fam = family_of(tid) if ":" in tid else tid
            if (
                r.domain in ("apricot", "apricot_tainted")
                or r.background_id.startswith("apricot:")
                or str(r.patch_key or "").startswith("apricot:")
            ):
                flag("v3_apricot_in_fit", f"{suite}/{r.sample_id}", "APRICOT test only")
            if fam in UTF:
                flag("v3_unseen_family_in_fit", f"{suite}/{r.sample_id}: {fam}")
            if suite == "train" and fam in VU:
                flag("v3_val_unseen_family_in_train", f"train/{r.sample_id}: {fam}")
            if suite == "train" and r.is_unseen_benign:
                flag("v3_unseen_benign_in_train", f"train/{r.sample_id}")
    return out
