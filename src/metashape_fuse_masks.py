"""Build orthomosaics of per-photo probability maps in a COPY of a Metashape project (run inside Metashape Pro).

  "C:\\Program Files\\Agisoft\\Metashape Pro\\metashape.exe" -r src\\metashape_fuse_masks.py
  (settings come from the environment: FUSE_PSX, FUSE_CHUNK, FUSE_PROBS, FUSE_WORK, FUSE_OUT)

FUSE_PSX   original project (opened read-only, never saved)
FUSE_CHUNK chunk label whose orthomosaic is the reference
FUSE_PROBS folder with <photo folder>/<camera label>_prob.png from src/predict.py --save-prob
FUSE_WORK  folder for the project copy (only that chunk is saved there)
FUSE_OUT   folder for the exported rasters (GeoTIFF; convert and delete them afterwards: they hold the location)

In the copy, every camera's photo is replaced by its probability map (same size, raw sensor orientation, so the
alignment and calibration stay valid). Then two orthomosaics are built on the chunk's DEM with the reference
orthomosaic's projection, region and resolution, so the exports are pixel-aligned with the reference:
  mosaic   MosaicBlending (each ortho pixel from one photo, as in the reference; ghosting filter off, because it
           looks at image content)
  average  AverageBlending (each ortho pixel = mean over all photos that see it)
A log with timings goes to FUSE_OUT/fuse_log.txt (no coordinates).
"""
import os, time
import Metashape as M

E = os.environ
out_dir = E["FUSE_OUT"]
os.makedirs(out_dir, exist_ok=True)
log = open(os.path.join(out_dir, "fuse_log.txt"), "a", encoding="utf-8")


def say(s):
    log.write(time.strftime("%H:%M:%S ") + s + "\n"); log.flush()


try:
    doc = M.Document()
    doc.open(E["FUSE_PSX"], read_only=True, ignore_lock=True)
    chunk = [c for c in doc.chunks if c.label == E["FUSE_CHUNK"]][0]
    os.makedirs(E["FUSE_WORK"], exist_ok=True)
    work = os.path.join(E["FUSE_WORK"], "fuse_copy.psx")
    t = time.time()
    doc.save(work, chunks=[chunk])
    doc = M.Document(); doc.open(work)
    chunk = doc.chunks[0]
    say(f"copied chunk {chunk.label} in {time.time()-t:.0f}s")

    ref = chunk.orthomosaic
    region = M.BBox(M.Vector([ref.left, ref.bottom]), M.Vector([ref.right, ref.top]))
    proj = ref.projection
    rx = ry = ref.resolution
    say(f"reference orthomosaic {ref.width}x{ref.height}, res {ref.resolution}")

    missing = 0
    for cam in chunk.cameras:
        folder = os.path.basename(os.path.dirname(cam.photo.path))
        p = os.path.join(E["FUSE_PROBS"], folder, cam.label + "_prob.png")
        if os.path.exists(p):
            cam.photo.path = p
        else:
            missing += 1; cam.enabled = False
    say(f"photos replaced by probability maps; missing {missing} (disabled)")
    doc.save()

    for name, mode in [("mosaic", M.BlendingMode.MosaicBlending), ("average", M.BlendingMode.AverageBlending)]:
        t = time.time()
        chunk.buildOrthomosaic(surface_data=M.DataSource.ElevationData, blending_mode=mode, fill_holes=True,
                               ghosting_filter=False, projection=proj, region=region,
                               resolution_x=0.01, resolution_y=0.01, replace_asset=False)
        tb = time.time() - t
        o = chunk.orthomosaic
        t = time.time()
        chunk.exportRaster(path=os.path.join(out_dir, f"fused_{name}.tif"), source_data=M.DataSource.OrthomosaicData,
                           projection=proj, region=region, resolution_x=rx, resolution_y=ry, save_alpha=True,
                           white_background=False)
        say(f"{name}: built {o.width}x{o.height} in {tb:.0f}s, exported in {time.time()-t:.0f}s")
        doc.save()
    say("done")
except Exception as e:
    say("ERR " + repr(e))
log.close()
M.app.quit()
