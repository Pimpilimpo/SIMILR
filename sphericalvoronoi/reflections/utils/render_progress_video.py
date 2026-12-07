#
# Shared helpers for the "--render" training-progress video feature.

import os

import numpy as np


def load_frame_rgb(path):
    """Load a training-progress PNG as an RGB uint8 numpy array [H, W, 3]."""
    import cv2 as _cv2
    img = _cv2.imread(path, _cv2.IMREAD_COLOR)          # cv2 decodes to BGR
    return _cv2.cvtColor(img, _cv2.COLOR_BGR2RGB)       # -> RGB (matches saved PNG)


def find_render_progress_dirs(model_path, name=None):
    """Locate the `render_progress` folders for a given model output base path.

    The frames live under `scene.model_path/render_progress`, where `scene.model_path`
    is `--model_path` plus an optional `--name` sub-folder (see prepare_output_and_logger).
    To be robust we search a small, explicit set of candidates and, as a fallback, any
    `render_progress` directory nested anywhere under `model_path`.

    Returns a list of absolute `render_progress` directories (deduped, existing only),
    ordered from most likely to least likely.
    """
    cands = []
    if model_path:
        base = os.path.abspath(model_path)
        cands.append(base)
        if name:
            cands.append(os.path.join(base, name))
        for scale in ("1.0",):                      # mirrored scale sub-dir (if any)
            cands.append(os.path.join(base, scale))
            if name:
                cands.append(os.path.join(base, name, scale))

    found = []
    seen = set()
    for base in cands:
        # render_progress = the dedicated --render folder (frame_000000 = GT, ...)
        for sub in ("render_progress", "saved_renders"):
            d = os.path.join(base, sub)
            if os.path.isdir(d) and d not in seen:
                found.append(d)
                seen.add(d)

    # Robust fallback: depth-limited recursive search for either folder.
    if not found and model_path and os.path.isdir(model_path):
        from pathlib import Path
        for path in Path(model_path).rglob("*"):
            if path.name in ("render_progress", "saved_renders") and path.is_dir():
                d = str(path)
                if d not in seen:
                    found.append(d)
                    seen.add(d)
            if len(found) > 10:                     # safety cap
                break
    return found


def _frame_index(fname):
    """Extract the integer index from a `frame_NNNNNN.png` filename, else None."""
    if fname.startswith("frame_") and fname.endswith(".png"):
        stem = fname[len("frame_"):-len(".png")]
        if stem.isdigit():
            return int(stem)
    return None


def collect_training_frames(render_dirs):
    """Collect `frame_*.png` files across one or more directories, ordered by index.

    Training frames can be split across `render_progress/` (GT + first frames) and
    `saved_renders/` (the rest) when `--render` ran with `--render_interval 1`. This
    merges them so a single action de-duplicated, correctly ordered list is produced.

    Returns a sorted list of absolute paths.
    """
    by_index = {}
    for d in render_dirs:
        if not d or not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            idx = _frame_index(fn)
            if idx is None:
                continue
            if idx in by_index:
                # Prefer whatever is present; path is identical if already added.
                continue
            by_index[idx] = os.path.join(d, fn)
    return [by_index[i] for i in sorted(by_index)]


def assemble_training_video(render_dirs, fmt="mp4", fps=20):
    """Assemble the recorded training-progress PNG frames into a video.

    `render_dirs` may be a single directory path or a list of directories. All
    `frame_*.png` files across them are merged and ordered by frame index
    (frame_000000 = GT, then iter 1 ... end). The merged frames are written as one of:

      * mp4 : via cv2.VideoWriter -- the frames are RGB, so they are flipped to BGR
              right before writing (OpenCV expects BGR). Without this flip the output
              has red/blue (and blue/yellow) swapped.
      * gif : via PIL (Pillow), which expects RGB -- no flip needed.
      * png : no-op (frames are the output).

    Returns the absolute path of the written file, the frame count, or None on failure.
    """
    if isinstance(render_dirs, str):
        render_dirs = [render_dirs]
    # Drop None / missing dirs.
    render_dirs = [d for d in (render_dirs or []) if d and os.path.isdir(d)]
    if not render_dirs:
        print("[--render] No render_progress/saved_renders dir to assemble.")
        return None, 0

    frame_paths = collect_training_frames(render_dirs)
    if not frame_paths:
        print("[--render] No frames found; nothing to assemble.")
        return None, 0

    # Read all frames once into memory (they are downscaled, so this is cheap).
    imgs = []
    for fp in frame_paths:
        try:
            imgs.append(load_frame_rgb(fp))
        except Exception as e:
            print(f"[--render] Skipping unreadable frame {os.path.basename(fp)}: {e}")
    if not imgs:
        print("[--render] No valid frames to assemble.")
        return None, 0

    # Output goes into the FIRST render_progress dir (create it if needed) so the
    # assembled video always lands next to the dedicated --render frames.
    os.makedirs(render_dirs[0], exist_ok=True)
    out_path = os.path.join(render_dirs[0], f"training_progress.{fmt}")
    n_frames = len(imgs)

    if fmt == "png":
        print(f"[--render] PNG frames kept in {render_dirs[0]} ({n_frames} frames). "
              f"Skipping video assembly (--render_format=png).")
        return render_dirs[0], n_frames

    h, w = imgs[0].shape[0], imgs[0].shape[1]

    if fmt == "gif":
        from PIL import Image as _PILImage
        im_pil = [_PILImage.fromarray(im) for im in imgs]
        im_pil[0].save(out_path, save_all=True, append_images=im_pil[1:],
                       duration=max(20, int(1000 / max(fps, 1))), loop=0)
        print(f"[--render] Wrote GIF: {out_path} ({n_frames} frames @ {fps} fps)")
        return out_path, n_frames

    # mp4
    try:
        import cv2 as _cv2
        # mp4v requires even frame dimensions.
        h = h if h % 2 == 0 else h - 1
        w = w if w % 2 == 0 else w - 1
        fourcc = _cv2.VideoWriter_fourcc(*"mp4v")
        writer = _cv2.VideoWriter(out_path, fourcc, fps, (w, h))
        for im in imgs:
            # `im` is RGB; cv2.VideoWriter expects BGR. Flip R<->B so the MP4 does NOT
            # have red/blue (and blue/yellow) swapped.
            bgr = im[:h, :w, :3][..., ::-1]
            writer.write(np.ascontiguousarray(bgr, dtype=np.uint8))
        writer.release()
        print(f"[--render] Wrote MP4: {out_path} ({n_frames} frames @ {fps} fps, "
              f"{w}x{h})")
        return out_path, n_frames
    except Exception as e:
        print(f"[--render] MP4 assembly failed ({e}); falling back to GIF.")
        if out_path.endswith(".mp4"):
            out_path = out_path.replace(".mp4", ".gif")
        from PIL import Image as _PILImage
        im_pil = [_PILImage.fromarray(im) for im in imgs]
        im_pil[0].save(out_path, save_all=True, append_images=im_pil[1:],
                       duration=max(20, int(1000 / max(fps, 1))), loop=0)
        print(f"[--render] Wrote GIF fallback: {out_path}")
        return out_path, n_frames
