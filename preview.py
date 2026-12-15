"""Append compact PNG previews to a validator product (also used by validator-neuro-mask)."""
import argparse
import base64
import io
import json
import os
import stat
from pathlib import Path
import tempfile


VOLUMES = (".nii", ".nii.gz", ".mgh", ".mgz")
RASTERS = (".png", ".jpg", ".jpeg")
MAX_FILES = 3
MAX_VOXELS = 32 * 1024 * 1024  # one 3-D frame; never load an entire 4-D series
MAX_PIXELS = 16 * 1024 * 1024
MAX_PNG_BYTES = 64 * 1024
MAX_PRODUCT_BYTES = 1024 * 1024 - 1024  # Amaretti reads up to 1 MiB
PANEL = 152
GENERATOR = "brainlife/validator-image-preview"
LABEL_COLORS = (
    (78, 198, 221), (248, 171, 86), (159, 217, 112), (221, 137, 212),
    (241, 215, 96), (128, 158, 238), (237, 130, 117), (109, 208, 170),
)


def image_files(config, rules, workdir):
    """Use validation's canonical filenames, including for extensionless uploads."""
    if rules is None:
        # The dedicated mask validator normalizes the filename when it copies the input.
        files = [{"id": "mask", "filename": "mask.nii.gz"}]
        rule_name = "neuro/mask"
    else:
        datatype = (config.get("_outputs") or [{}])[0].get("datatype")
        rule = rules.get(datatype) or {}
        files = rule.get("files", [])
        rule_name = rule.get("name", "")
    declared_paths = []
    for rank, field in enumerate(files):
        name = field.get("filename", "")
        source = config.get(field["id"])
        if not isinstance(source, str) or not name.lower().endswith(VOLUMES + RASTERS):
            continue
        path = workdir / "output" / name
        if not path.is_file():
            path = workdir / source
        if path.is_file():
            declared_paths.append(path)
            yield rank, name, path, rule_name == "neuro/parcellation/volume"

    # App-produced generic/image outputs can use their own filenames. Only examine
    # the validated output directory and the catalog-defined images/ directory.
    if rule_name not in ("generic/image/png", "generic/images"):
        return
    output = workdir / "output"
    folders = [output, output / "images"] if rule_name == "generic/images" else [output]
    for folder in folders:
        if folder.is_dir():
            for path in folder.iterdir():
                name = str(path.relative_to(output))
                if not path.name.lower().endswith(RASTERS) or not path.is_file():
                    continue
                # The validator can archive image.png and the producer's original name for one file.
                if any(path.samefile(declared) for declared in declared_paths):
                    continue
                yield len(files), name, path, False


def resize_slice(pixels, visible, size):
    import numpy as np
    from PIL import Image

    tile = Image.fromarray(pixels).resize(size, Image.NEAREST)
    if size[0] >= pixels.shape[1] and size[1] >= pixels.shape[0]:
        return tile
    # A nearest-neighbor sample can miss a small foreground structure altogether.
    # Fill only sampled background pixels that covered a finite, nonzero source.
    target = np.array(tile)
    y, x = np.nonzero(visible)
    dest_y = (2 * y + 1) * size[1] // (2 * pixels.shape[0])
    dest_x = (2 * x + 1) * size[0] // (2 * pixels.shape[1])
    sampled = target[dest_y, dest_x]
    missed = np.all(sampled == 0, axis=1) if sampled.ndim == 2 else sampled == 0
    target[dest_y[missed], dest_x[missed]] = pixels[y[missed], x[missed]]
    return Image.fromarray(target)


def volume_preview(path, categorical):
    import nibabel as nib
    import numpy as np
    from PIL import Image, ImageDraw

    image = nib.load(str(path))
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image, nib.MGHImage)):
        raise ValueError("unsupported spatial image format")
    shape = image.shape
    if len(shape) not in (3, 4) or any(n <= 0 for n in shape):
        raise ValueError("requires a 3-D or 4-D image")
    if int(shape[0]) * int(shape[1]) * int(shape[2]) > MAX_VOXELS or max(shape[:3]) > 2048:
        raise ValueError("first volume exceeds the preview size limit")
    dtype = image.get_data_dtype()
    if dtype.kind not in "biuf" or dtype.itemsize > 8:
        raise ValueError("unsupported voxel type")

    affine = image.affine
    if affine is None or not np.isfinite(affine).all():
        raise ValueError("missing or invalid image orientation")
    orientation = nib.orientations.io_orientation(affine)
    if not np.isfinite(orientation).all():
        raise ValueError("undefined image axis")
    spacing = nib.affines.voxel_sizes(affine)[np.argsort(orientation[:, 0])]
    if not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("invalid voxel sizes")
    # Slice the disk proxy first; canonicalizing the original would read all frames.
    first = image.dataobj[:, :, :, 0] if len(shape) == 4 else np.asanyarray(image.dataobj)
    data = nib.orientations.apply_orientation(first, orientation)
    foreground = np.isfinite(data) & (data != 0)
    planes = []
    sizes = []
    indexes = []
    for axis in range(3):
        other_axes = tuple(index for index in range(3) if index != axis)
        count = foreground.sum(axis=other_axes)
        # Densest nonzero slice, with central tie-breaking, catches off-center masks.
        tied = np.flatnonzero(count == count.max())
        index = int(tied[np.argmin(np.abs(tied - (len(count) - 1) / 2))])
        indexes.append(index)
        key = [slice(None)] * 3
        key[axis] = index
        plane = np.flipud(data[tuple(key)].T)
        planes.append(plane)
        width, height = [data.shape[i] * spacing[i] for i in other_axes]
        scale = PANEL / max(width, height)
        sizes.append((max(1, int(round(width * scale))), max(1, int(round(height * scale)))))

    samples = np.concatenate([plane[np.isfinite(plane) & (plane != 0)] for plane in planes])
    if len(samples):
        low, high = np.percentile(samples, (2, 98))
        if high <= low:
            low, high = float(samples.min()), float(samples.max())
    canvas = Image.new("RGB", (3 * PANEL, PANEL + 19))
    draw = ImageDraw.Draw(canvas)
    for axis, (plane, size, title) in enumerate(zip(planes, sizes, ("Sagittal", "Coronal", "Axial"))):
        visible = np.isfinite(plane) & (plane != 0)
        if categorical:
            pixels = np.zeros(plane.shape + (3,), dtype=np.uint8)
            color = np.remainder(plane[visible], len(LABEL_COLORS)).astype(int)
            pixels[visible] = np.asarray(LABEL_COLORS, dtype=np.uint8)[color]
        else:
            pixels = np.zeros(plane.shape, dtype=np.uint8)
            if np.any(visible):
                if high > low:
                    values = plane[visible].astype(np.float64)
                    pixels[visible] = 32 + 223 * np.clip((values - low) / (high - low), 0, 1)
                else:
                    pixels[visible] = 230
        tile = resize_slice(pixels, visible, size)
        canvas.paste(tile, (axis * PANEL + (PANEL - size[0]) // 2, (PANEL - size[1]) // 2))
        draw.text((axis * PANEL + 4, PANEL + 2), "{} {}".format(title, indexes[axis]), fill="white")
    description = "Native voxel slices ordered by the nearest anatomical axes, with voxel aspect ratios preserved."
    if len(shape) == 4:
        description += " First of {} volumes.".format(shape[3])
    if not len(samples):
        description += " No finite nonzero voxels in this volume."
    if categorical:
        description += " Colors distinguish labels and can repeat."
    return canvas, description


def raster_preview(path):
    from PIL import Image

    with Image.open(str(path)) as image:
        if image.format not in ("PNG", "JPEG"):
            raise ValueError("unsupported raster format")
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("image exceeds the preview size limit")
        exif = image._getexif() if image.format == "JPEG" else None
        orientation = (exif or {}).get(274)
        image.thumbnail((320, 320), Image.LANCZOS)
        transforms = {2: Image.FLIP_LEFT_RIGHT, 3: Image.ROTATE_180, 4: Image.FLIP_TOP_BOTTOM,
                      5: Image.TRANSPOSE, 6: Image.ROTATE_270, 7: Image.TRANSVERSE, 8: Image.ROTATE_90}
        if orientation in transforms:
            image = image.transpose(transforms[orientation])
        rgba = image.convert("RGBA")
        opaque = Image.new("RGB", rgba.size, (224, 224, 224))
        opaque.paste(rgba, mask=rgba.getchannel("A"))
        return opaque, "Thumbnail of the uploaded image; transparency is shown on light gray."


def encode_png(image):
    from PIL import Image

    image = image.quantize(colors=128)
    while True:
        output = io.BytesIO()
        image.save(output, format="PNG")
        if output.tell() <= MAX_PNG_BYTES:
            return base64.b64encode(output.getvalue()).decode("ascii")
        image = image.resize((max(1, image.width * 3 // 4), max(1, image.height * 3 // 4)), Image.NEAREST)


def update_product(config_path, product_path, rules_path=None, runtime_failed=False):
    config = json.loads(config_path.read_text())
    product = json.loads(product_path.read_text())
    rules = json.loads(rules_path.read_text()) if rules_path else None
    # Keep bounded state even if a generic/images collection has many files.
    files = []
    total = 0
    for candidate in (() if runtime_failed else image_files(config, rules, config_path.parent)):
        total += 1
        files.append(candidate)
        files.sort(key=lambda item: (item[0], item[1]))
        del files[MAX_FILES:]
    generated = []
    warnings = []
    if runtime_failed:
        warnings.append("Mask preview generation could not run; the original mask is available in the dataset viewer."
                        if rules_path is None else "Image preview runtime failed; see the validator log for details.")
    for _, name, path, categorical in files:
        try:
            if name.lower().endswith(VOLUMES):
                image, desc = volume_preview(path, categorical)
            else:
                image, desc = raster_preview(path)
            if total > MAX_FILES:
                desc += " Preview generation is limited to {} of {} image files.".format(MAX_FILES, total)
            generated.append({"type": "image/png", "name": name, "desc": desc, "base64": encode_png(image),
                              "generated_by": GENERATOR})
        except Exception as error:
            warnings.append("Preview unavailable for {}: {}".format(name, error))
    entries = product.get("brainlife", [])
    kept = entries if runtime_failed else [entry for entry in entries if not (
        isinstance(entry, dict) and entry.get("generated_by") == GENERATOR)]
    if generated or kept != entries:
        product["brainlife"] = kept + generated
    for warning in warnings:
        print("WARNING", warning)
        if warning not in product.setdefault("warnings", []):
            product["warnings"].append(warning)
    if rules_path is None:
        product.pop("secondary", None)
        if product.get("errors") == []:
            try:
                (config_path.parent / "secondary").lstat()
            except FileNotFoundError:
                product["secondary"] = False
            except OSError:
                pass  # An inconclusive lookup leaves archiving to the warehouse.
    elif not generated and not warnings and entries == kept:
        return
    # Amaretti reads the entire JSON document with a 1 MiB limit, including any
    # existing products and warnings. Never discard those to make a preview fit.
    def serialize():
        return json.dumps(product, separators=(",", ":"), allow_nan=False).encode("ascii")

    payload = serialize()
    budget_warning = "Some image previews were omitted to fit the product size limit."
    while len(payload) > MAX_PRODUCT_BYTES and generated:
        generated.pop()
        product["brainlife"] = kept + generated
        if budget_warning not in product.setdefault("warnings", []):
            product["warnings"].append(budget_warning)
            print("WARNING", budget_warning)
        payload = serialize()
    if len(payload) > MAX_PRODUCT_BYTES:
        print("WARNING: product is too large for preview updates; retaining the original.")
        return

    # Interruption must leave validation's original errors and primary output metadata intact.
    with tempfile.NamedTemporaryFile(mode="wb", dir=str(product_path.parent), delete=False) as tmp:
        try:
            os.fchmod(tmp.fileno(), stat.S_IMODE(product_path.stat().st_mode))
            tmp.write(payload)
            tmp.close()
            os.replace(tmp.name, str(product_path))
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--product", type=Path, default=Path("product.json"))
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--runtime-failed", action="store_true", help="record an optional runtime failure")
    args = parser.parse_args()
    update_product(args.config, args.product, args.rules, args.runtime_failed)
