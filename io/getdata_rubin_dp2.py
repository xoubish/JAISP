#!/usr/bin/env python3
"""Rubin DP2 deep-coadd tiles for the JAISP DR1 retrain. Runs on the Rubin Science Platform.

Rubin only: the Euclid side is fetched separately from the tile centres written here.
Output tiles use the paper-1 schema and flat naming, so the existing loaders read them:

    tile_x00256_y00512_tract5063_patch_14.npz
    keys: img, var, mask [nband, 512, 512], wcs_hdr, x0, y0, tile_id,
          ra_center, dec_center, tile_size, stride, bands

Steps, in this order on the science platform (notebook terminal, Large container):

    # 1. which patches have coadds in the field, in which bands, and how big is the download?
    python getdata_rubin_dp2.py coverage --field edfs_b

    # 2. load one coadd and print its type and attributes (sanity check of the accessors)
    python getdata_rubin_dp2.py inspect --field edfs_b

    # 3. smoke test on two patches, then the full run (resumable: rerun the same command)
    python getdata_rubin_dp2.py fetch --field edfs_b --max-patches 2
    python getdata_rubin_dp2.py fetch --field edfs_b --tar-every 20

Written from the DP2 tutorial notebooks (github.com/lsst/tutorial-notebooks, DP2/,
Science Pipelines r30.0.11); not yet run against DP2. What changed from DP1:

- Butler("dp2", collections="dp2"), skymap lsst_cells_v2.
- deep_coadd is an lsst.images CellCoadd, not an afw ExposureF: arrays are
  .image.array / .variance.array, the pixel origin is .bbox (tract coordinates),
  the WCS is .sky_projection, and no-data pixels have infinite variance.
- The mask is bit-packed with renamed planes and release-dependent bit values.
  It is converted here to an int32 mask with the DP1 bit values the JAISP code
  expects (NO_DATA=256, SAT=2, DETECTED=32, ...); see LEGACY_BITS and the
  mask_bits.json written next to the tiles.

Tutorials recommend the scratch area /deleted-sundays/<username>/ for large
temporary files (it is wiped on Sundays); pass it with --out-dir.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

REPO = "dp2"
COLLECTION = "dp2"
DATASET_TYPE = "deep_coadd"
BANDS = ("u", "g", "r", "i", "z", "y")
TILE_SIZE = 512
STRIDE = 256

# Generous search circles (ra, dec, radius in deg). They only bound the search:
# the patches actually used are those the butler has coadds for.
FIELDS = {
    # DDF centres and visit radii from dp2.lsst.io/overview/observations.html:
    # EDFS a (59.2, -49.2; 1.5), EDFS b (63.2, -47.8; 1.5), ECDFS (53.0, -28.1; 1.0), COSMOS (150.1, 2.1; 1.0)
    "edfs": (61.2, -48.5, 3.2),      # one circle around both EDFS pointings
    "edfs_a": (59.2, -49.2, 1.7),    # no u-band coadd depth listed for this pointing
    "edfs_b": (63.2, -47.8, 1.7),
    "ecdfs": (53.0, -28.1, 1.2),
    "cosmos": (150.1, 2.1, 1.2),
}

# DP2 mask plane -> bit value in the tile mask. The first block reproduces the DP1
# (afw) values used throughout JAISP; the rest are planes that are new in cell coadds.
LEGACY_BITS = {
    "BAD": 1, "SATURATED": 2, "INTERPOLATED": 4, "COSMIC_RAY": 8, "DETECTION_EDGE": 16,
    "DETECTED": 32, "DETECTED_NEGATIVE": 64, "SUSPECT": 128, "NO_DATA": 256,
    "CLIPPED": 1 << 16, "REJECTED": 1 << 17, "INEXACT_PSF": 1 << 18,
}
NO_DATA_BIT = LEGACY_BITS["NO_DATA"]

MANIFEST_COLS = ["file", "tract", "patch", "x0", "y0", "ra_center", "dec_center", "bands", "valid_frac"]


# ---------------------------------------------------------------- pure helpers

def iter_tile_positions(h, w, tile_size, stride):
    for y0 in range(0, h - tile_size + 1, stride):
        for x0 in range(0, w - tile_size + 1, stride):
            yield x0, y0


def tile_filename(x0, y0, tract, patch):
    return f"tile_x{x0:05d}_y{y0:05d}_tract{tract}_patch_{patch}.npz"


def circle_vertices(ra, dec, radius, n=16):
    """Vertices (deg) of an n-gon around a sky circle, good enough to select patches."""
    out = []
    for k in range(n):
        t = 2 * math.pi * k / n
        d = dec + radius * math.sin(t)
        r = ra + radius * math.cos(t) / max(math.cos(math.radians(d)), 1e-6)
        out.append((r % 360.0, d))
    return out


def resolve_region(args):
    if args.ra is not None and args.dec is not None:
        return args.ra, args.dec, (args.radius if args.radius is not None else 1.0)
    if args.field is None:
        sys.exit("give --field or --ra/--dec")
    ra, dec, radius = FIELDS[args.field]
    return ra, dec, (args.radius if args.radius is not None else radius)


def region_label(args):
    return args.field if args.field else f"ra{args.ra:.2f}_dec{args.dec:+.2f}"


# ---------------------------------------------------------------- butler helpers

def open_butler(args, with_collection=True):
    from lsst.daf.butler import Butler
    if with_collection:
        return Butler(args.repo, collections=args.collection)
    return Butler(args.repo)


def query_refs(butler, dataset_type, where, bind=None):
    try:
        return list(butler.query_datasets(dataset_type, where=where, bind=bind or {}, limit=None, explain=False))
    except TypeError:  # older butler without limit/explain
        return list(butler.registry.queryDatasets(dataset_type, where=where, bind=bind or {}))


def find_coverage(butler, args):
    """Patches in the region that have coadds. Returns (skymap_name, skymap, rows).

    Each row: dict(tract, patch, ra, dec, bands, area_deg2, shape).
    """
    import lsst.geom as geom
    import lsst.sphgeom as sphgeom

    ra, dec, radius = resolve_region(args)
    region = sphgeom.Region.from_ivoa_pos(f"CIRCLE {ra} {dec} {radius}")
    have, skymap_name = {}, args.skymap
    for b in args.bands:
        refs = query_refs(butler, args.dataset_type,
                          where="patch.region OVERLAPS :region AND band = :band",
                          bind={"region": region, "band": b})
        for ref in refs:
            skymap_name = skymap_name or ref.dataId["skymap"]
            have.setdefault((int(ref.dataId["tract"]), int(ref.dataId["patch"])), []).append(b)
    if not have:
        return skymap_name, None, []

    skymap = butler.get("skyMap", skymap=skymap_name)
    tracts, rows = {}, []
    for (tract, patch) in sorted(have):
        if tract not in tracts:
            tracts[tract] = skymap.generateTract(tract)
        tract_info = tracts[tract]
        wcs = tract_info.getWcs()
        scale = wcs.getPixelScale().asDegrees()
        p = tract_info.getPatchInfo(patch)
        inner, outer = p.getInnerBBox(), p.getOuterBBox()
        c = wcs.pixelToSky(geom.Point2D(inner.getCenter()))
        rows.append(dict(
            tract=tract, patch=patch, bands=have[(tract, patch)],
            ra=c.getRa().asDegrees(), dec=c.getDec().asDegrees(),
            area_deg2=inner.getWidth() * inner.getHeight() * scale * scale,
            shape=(outer.getHeight(), outer.getWidth()),
        ))
    return skymap_name, skymap, rows


def read_planes(coadd, extra_bits):
    """image, variance, legacy-bit int32 mask and tract-pixel origin of a CellCoadd."""
    img = np.asarray(coadd.image.array, dtype=np.float32)
    var = np.asarray(coadd.variance.array, dtype=np.float32)
    mask = np.zeros(img.shape, dtype=np.int32)
    for name in coadd.mask.schema.names:
        if name is None:
            continue
        if name not in LEGACY_BITS and name not in extra_bits:
            extra_bits[name] = 1 << (19 + len(extra_bits))
        bit = LEGACY_BITS.get(name) or extra_bits[name]
        mask[np.asarray(coadd.mask.get(name), dtype=bool)] |= bit
    return img, var, mask, (coadd.bbox.x.start, coadd.bbox.y.start)


def check_wcs(coadd, wcs_full, origin, tol_mas=1.0):
    """The tile headers come from the skymap tract WCS; confirm it matches the coadd's own."""
    import lsst.geom as geom
    gx, gy = origin[0] + 1000, origin[1] + 1000
    try:
        sc = coadd.sky_projection.pixel_to_sky(x=gx, y=gy)
        ra1, dec1 = float(sc.ra.deg), float(sc.dec.deg)
    except Exception as e:
        print(f"  WARNING: could not cross-check the WCS ({e}); check tile positions by hand")
        return
    sp = wcs_full.pixelToSky(geom.Point2D(gx, gy))
    d_ra = (sp.getRa().asDegrees() - ra1) * math.cos(math.radians(dec1))
    sep = math.hypot(d_ra, sp.getDec().asDegrees() - dec1) * 3.6e6
    if sep > tol_mas:
        sys.exit(f"tract WCS and coadd sky_projection disagree by {sep:.2f} mas at tract pixel ({gx}, {gy})")


def tile_wcs(wcs_full, gx0, gy0, tile_size):
    """Sky centre and FITS header dict of a tile whose origin is tract pixel (gx0, gy0)."""
    import lsst.geom as geom
    c = (tile_size - 1) / 2.0
    sp = wcs_full.pixelToSky(geom.Point2D(gx0 + c, gy0 + c))
    local = wcs_full.copyAtShiftedPixelOrigin(geom.Extent2D(-gx0, -gy0))
    md = local.getFitsMetadata()
    return sp.getRa().asDegrees(), sp.getDec().asDegrees(), {k: md.getScalar(k) for k in md.names()}


# ---------------------------------------------------------------- commands

def cmd_discover(args):
    butler = open_butler(args, with_collection=False)
    reg = butler.registry
    for title, fn in [
        ("collections matching *dp2*", lambda: sorted(reg.queryCollections("*dp2*"))),
        ("dataset types matching *coadd*", lambda: sorted(dt.name for dt in reg.queryDatasetTypes("*coadd*"))),
        ("skymaps", lambda: sorted({d["skymap"] for d in reg.queryDataIds("skymap")})),
    ]:
        print(f"\n== {title}")
        try:
            for x in fn():
                print("  ", x)
        except Exception as e:  # keep going: each listing is independent
            print(f"   failed: {e}")


def cmd_inspect(args):
    """Load one coadd in the region and print what the object looks like."""
    butler = open_butler(args)
    skymap_name, _, rows = find_coverage(butler, args)
    if not rows:
        sys.exit("no coadd patches in this region")
    r = rows[len(rows) // 2]
    data_id = {"tract": r["tract"], "patch": r["patch"], "band": r["bands"][0], "skymap": skymap_name}
    obj = butler.get(args.dataset_type, dataId=data_id)
    print("dataId:", data_id)
    print("type:", type(obj).__module__ + "." + type(obj).__qualname__)
    print("attributes:", [a for a in dir(obj) if not a.startswith("_")])
    print("image array:", obj.image.array.shape, obj.image.array.dtype, " bbox:", obj.bbox)
    print("mask array:", obj.mask.array.shape, obj.mask.array.dtype, " planes:", list(obj.mask.schema.names))
    for name in ("image", "variance", "mask", "sky_projection", "fits_wcs", "bbox"):
        sub = getattr(obj, name, None)
        if sub is not None:
            print(f"\n.{name}: {type(sub).__module__}.{type(sub).__qualname__}")
            print("  ", [a for a in dir(sub) if not a.startswith("_")])


def print_coverage(rows, args):
    n = len(rows)
    full = [r for r in rows if all(b in r["bands"] for b in args.bands)]
    print(f"patches with any coadd: {n}   with all of {''.join(args.bands)}: {len(full)}")
    for b in args.bands:
        sel = [r for r in rows if b in r["bands"]]
        print(f"  {b}: {len(sel):5d} patches  ~{sum(r['area_deg2'] for r in sel):6.2f} deg2")
    use = rows if args.allow_missing_bands else full
    area = sum(r["area_deg2"] for r in use)
    ntiles = sum(len(list(iter_tile_positions(*r["shape"], args.tile_size, args.stride))) for r in use)
    raw_gb = ntiles * len(args.bands) * args.tile_size ** 2 * 12 / 1e9
    print(f"to fetch: {len(use)} patches, ~{area:.2f} deg2, {ntiles} tiles at stride {args.stride}, "
          f"{raw_gb:.0f} GB uncompressed (compressed is typically about half)")


def cmd_coverage(args):
    butler = open_butler(args)
    skymap_name, _, rows = find_coverage(butler, args)
    print(f"skymap: {skymap_name}   region: {resolve_region(args)}")
    if not rows:
        print("no coadd patches in this region")
        return
    out = Path(args.out_csv or f"coverage_{region_label(args)}_dp2.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tract", "patch", "ra", "dec", "bands", "area_deg2"])
        for r in rows:
            w.writerow([r["tract"], r["patch"], f"{r['ra']:.6f}", f"{r['dec']:.6f}",
                        "".join(r["bands"]), f"{r['area_deg2']:.6f}"])
    print_coverage(rows, args)
    print(f"wrote {out}")


def write_patch_tiles(planes, origin, wcs_full, bands, tract, patch, out_dir, args, wcs_fn=tile_wcs):
    """Tile one patch. planes[band] = (img, var, mask); origin = tract pixel of array [0, 0].

    Returns (manifest_rows, files_written).
    """
    px0, py0 = origin
    img = {b: planes[b][0] for b in bands}
    var = {b: planes[b][1] for b in bands}
    msk = {b: planes[b][2] for b in bands}
    h, w = img[bands[0]].shape
    ts = args.tile_size

    rows, files = [], []
    for x0, y0 in iter_tile_positions(h, w, ts, args.stride):
        sl = (slice(y0, y0 + ts), slice(x0, x0 + ts))
        imgs = np.stack([img[b][sl] for b in bands]).astype(np.float32)
        masks = np.stack([msk[b][sl] for b in bands]).astype(np.int32)
        vars_ = np.stack([var[b][sl] for b in bands]).astype(np.float32)
        valid = np.isfinite(imgs) & np.isfinite(vars_) & ((masks & NO_DATA_BIT) == 0)
        valid_frac = float(valid.mean())
        if valid_frac < args.min_valid_frac:
            continue
        ra_c, dec_c, hdr = wcs_fn(wcs_full, px0 + x0, py0 + y0, ts)
        tile_id = f"tile_x{x0:05d}_y{y0:05d}"
        fn = out_dir / tile_filename(x0, y0, tract, patch)
        np.savez_compressed(
            fn, img=imgs, var=vars_, mask=masks, wcs_hdr=hdr,
            x0=np.int32(x0), y0=np.int32(y0), tile_id=np.bytes_(tile_id),
            ra_center=np.float64(ra_c), dec_center=np.float64(dec_c),
            tile_size=np.int32(ts), stride=np.int32(args.stride), bands=np.array(list(bands)),
        )
        with np.errstate(invalid="ignore"):
            rms = [float(np.sqrt(np.nanmedian(np.where(valid[i], vars_[i], np.nan)))) if valid[i].any() else float("nan")
                   for i in range(len(bands))]
        rows.append([fn.name, tract, patch, x0, y0, f"{ra_c:.7f}", f"{dec_c:.7f}", "".join(bands),
                     f"{valid_frac:.4f}"] + [f"{rms[bands.index(b)]:.5g}" if b in bands else "" for b in args.bands])
        files.append(fn)
    return rows, files


def cmd_fetch(args):
    butler = open_butler(args)
    skymap_name, skymap, cov = find_coverage(butler, args)
    if not cov:
        sys.exit("no coadd patches in this region")
    if not args.allow_missing_bands:
        cov = [r for r in cov if all(b in r["bands"] for b in args.bands)]
    if args.max_patches:
        cov = cov[:args.max_patches]
    print(f"skymap: {skymap_name}")
    print_coverage(cov, args)

    out_dir = Path(args.out_dir or f"rubin_tiles_{region_label(args)}_dp2")
    done_dir = out_dir / "_done"
    tar_dir = out_dir / "_archives"
    done_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.csv"
    if not manifest.exists():
        with open(manifest, "w", newline="") as f:
            csv.writer(f).writerow(MANIFEST_COLS + [f"rms_{b}" for b in args.bands])

    batch, n_in_batch = [], 0

    def flush():
        nonlocal batch, n_in_batch
        if not batch:
            return
        tar_dir.mkdir(exist_ok=True)
        k = len(list(tar_dir.glob("batch_*.tar"))) + 1
        tmp = tar_dir / f"batch_{k:05d}.tar.part"
        with tarfile.open(tmp, "w") as tar:  # npz is already compressed
            for p in batch:
                tar.add(p, arcname=f"{out_dir.name}/{p.name}")
        tmp.rename(tar_dir / f"batch_{k:05d}.tar")
        print(f"  archived {len(batch)} tiles -> {tar_dir / f'batch_{k:05d}.tar'}")
        if args.delete_after_tar:
            for p in batch:
                p.unlink()
        batch, n_in_batch = [], 0

    extra_bits = {}
    t0, n_tiles = time.time(), 0
    for i, r in enumerate(cov, 1):
        tract, patch = r["tract"], r["patch"]
        marker = done_dir / f"tract{tract}_patch_{patch}.done"
        if marker.exists():
            continue
        wcs_full = skymap.generateTract(tract).getWcs()
        planes, bands, origin = {}, [], None
        for b in args.bands:
            if b not in r["bands"]:
                continue
            try:
                coadd = butler.get(args.dataset_type,
                                   dataId={"tract": tract, "patch": patch, "band": b, "skymap": skymap_name})
                *arrays, org = read_planes(coadd, extra_bits)
                if origin is None:
                    origin = org
                    check_wcs(coadd, wcs_full, origin)
                elif org != origin or arrays[0].shape != planes[bands[0]][0].shape:
                    raise RuntimeError(f"bbox differs from band {bands[0]}")
                planes[b] = arrays
                bands.append(b)
                del coadd
            except Exception as e:
                print(f"  tract {tract} patch {patch} band {b} failed: {e}")
        if not bands or (not args.allow_missing_bands and len(bands) < len(args.bands)):
            print(f"[{i}/{len(cov)}] tract {tract} patch {patch}: skipped, bands loaded: {''.join(bands) or 'none'}")
            continue
        rows, files = write_patch_tiles(planes, origin, wcs_full, bands, tract, patch, out_dir, args)
        (out_dir / "mask_bits.json").write_text(json.dumps({**LEGACY_BITS, **extra_bits}, indent=1))
        with open(manifest, "a", newline="") as f:
            csv.writer(f).writerows(rows)
        marker.write_text(f"{len(files)}\n")
        n_tiles += len(files)
        print(f"[{i}/{len(cov)}] tract {tract} patch {patch}: {len(files)} tiles "
              f"({n_tiles} this run, {(time.time() - t0) / 60:.1f} min)")
        if args.tar_every:
            batch += files
            n_in_batch += 1
            if n_in_batch >= args.tar_every:
                flush()
    flush()
    print(f"done: {n_tiles} tiles written this run -> {out_dir}")


# ---------------------------------------------------------------- cli

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--collection", default=COLLECTION)
    ap.add_argument("--dataset-type", default=DATASET_TYPE)
    ap.add_argument("--skymap", default=None, help="default: taken from the coadds (lsst_cells_v2 in DP2)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("discover", help="list collections, coadd dataset types and skymaps (only if the defaults fail)")

    def region(p):
        p.add_argument("--field", choices=sorted(FIELDS))
        p.add_argument("--ra", type=float)
        p.add_argument("--dec", type=float)
        p.add_argument("--radius", type=float, help="deg; overrides the field default")
        p.add_argument("--bands", default="".join(BANDS), type=lambda s: tuple(s))
        p.add_argument("--tile-size", type=int, default=TILE_SIZE)
        p.add_argument("--stride", type=int, default=STRIDE)
        p.add_argument("--allow-missing-bands", action="store_true",
                       help="also use patches that lack some of --bands (default: skip them)")

    p = sub.add_parser("coverage", help="patches with coadds in the region, per band, and download size")
    region(p)
    p.add_argument("--out-csv")

    p = sub.add_parser("inspect", help="load one coadd and print its type and attributes")
    region(p)

    p = sub.add_parser("fetch", help="write tiles")
    region(p)
    p.add_argument("--out-dir")
    p.add_argument("--min-valid-frac", type=float, default=0.5,
                   help="skip tiles with less than this fraction of finite, non-NO_DATA pixels")
    p.add_argument("--max-patches", type=int, help="stop after this many patches (smoke test)")
    p.add_argument("--tar-every", type=int, default=0, help="tar the tiles of every N patches for transfer")
    p.add_argument("--delete-after-tar", action="store_true")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"discover": cmd_discover, "coverage": cmd_coverage, "inspect": cmd_inspect, "fetch": cmd_fetch}[args.cmd](args)


if __name__ == "__main__":
    main()
