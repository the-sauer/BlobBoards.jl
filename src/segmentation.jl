# =============================================================================
# Board segmentation sidecar (`.seg.h5`) — training data for the predetector
# =============================================================================
#
# The `.tracks` builder knows, for every sampled frame, which boards it tracked
# and their world→image homographies. The sidecar keeps what a segmentation
# network needs from that: the frame itself (UNaugmented — augmentation is the
# trainer's job, so the stored label is exact for the stored pixels) and a label
# map of where the boards are.
#
# Foreground is the region WITH BLOBS IN IT: the world-space bounding box of the
# board's blob discs (centre ± cutoff·σ), projected into the frame. Margins,
# rulers and corner cells outside that box are background.
#
# Pixel convention: the detector's (x = col, y = row) coordinates with the
# centre of pixel `[i, j]` at `(x, y) = (j, i)` — the convention `_sample_grid`
# and the debug overlays use for the same homographies. Homographies stored in
# the sidecar map world → the STORED (possibly downscaled) image in that
# convention.
#
# Layout (one group per media item; F frames, B boards, image H×W):
#
#   /                      attrs: schema = "blobboards/seg/v1", ignore_label = 255
#   /media/<name>/images        (H,W,F)   UInt8  grayscale frame
#   /media/<name>/labels        (H,W,F)   UInt8  0 background, k board uids[k], 255 ignore
#   /media/<name>/frame_idx     (F)       Int32  index into the sampled frame list (= .tracks frame_id)
#   /media/<name>/video_frame   (F)       Int32  1-based frame number in the source video (1 for a photo)
#   /media/<name>/homographies  (3,3,B,F) Float64 world → stored image; NaN where board absent
#   /media/<name>/quads         (2,4,B,F) Float32 projected blob box corners (x,y); NaN where absent
#   /media/<name>/n_inliers     (B,F)     Int32  0 where absent
#   /media/<name>/quality       (B,F)     Float32 NaN where absent
#   /media/<name>/view_angles   (B,F)     Float32 radians; NaN where absent
#   /media/<name>/areas         (B,F)     Int32  label pixels of board k
#   /media/<name>/suspicion     (F)       Float32 review priority (higher = look first)
#   /media/<name>/suspicion_flags (F)     UInt8  SEG_FLAG_* bits explaining `suspicion`
#     attrs: uids, source, stride, max_side, source_size = [rows, cols], foreground = "blob_bbox"

using Colors: RGBA   # the review page's label overlay

const SEG_SCHEMA = "blobboards/seg/v1"
const SEG_FOREGROUND = "blob_bbox"
const SEG_IGNORE_LABEL = 0xff

# Why a frame is suspicious — one bit each, stored per frame and shown on the
# review page. Weights are in `_SEG_FLAG_WEIGHTS`.
const SEG_FLAG_GAP = 0x01        # a board tracked in the frames before AND after, not here: likely miss
const SEG_FLAG_ISOLATED = 0x02   # a board tracked here but in neither neighbour: possible false board
const SEG_FLAG_LOW_INLIERS = 0x04
const SEG_FLAG_AREA_JUMP = 0x08  # a board's area changed > 2× from the previous frame (scale jumps, not motion)
const SEG_FLAG_TINY = 0x10       # a board covers < 0.1 % of the frame
const SEG_FLAG_OBLIQUE = 0x20    # a board seen at > 70° obliquity
const SEG_FLAG_EMPTY = 0x40      # no board in the frame at all

const _SEG_FLAG_WEIGHTS = (
    (SEG_FLAG_GAP, 1.0f0, "gap"),
    (SEG_FLAG_ISOLATED, 0.5f0, "isolated"),
    (SEG_FLAG_LOW_INLIERS, 0.5f0, "low inliers"),
    (SEG_FLAG_AREA_JUMP, 0.5f0, "area jump"),
    (SEG_FLAG_TINY, 0.3f0, "tiny"),
    (SEG_FLAG_OBLIQUE, 0.3f0, "oblique"),
    (SEG_FLAG_EMPTY, 0.2f0, "empty"),
)

# The world-space (unitless mm, y-up) bounding box of a board's blob discs:
# every blob centre ± its printed disc radius (cutoff·σ).
function _blob_rect(world_geom, cutoff::Real)
    xlo = ylo = Inf
    xhi = yhi = -Inf
    for d in world_geom
        c = ustrip.(centroid(d))   # (audited) :world blobs are bare mm by contract; defensive strip
        r = cutoff * ustrip(VgtkCore.scale(d))   # (audited) bare σ in mm
        xlo = min(xlo, c[1] - r); xhi = max(xhi, c[1] + r)
        ylo = min(ylo, c[2] - r); yhi = max(yhi, c[2] + r)
    end
    isfinite(xlo) || throw(ArgumentError("a board with no blobs has no blob region"))
    return GeometryBasics.Rect2(xlo, ylo, xhi - xlo, yhi - ylo)
end

_blob_rect(board) = _blob_rect(blobs(board.bundle, :world), Float64(cutoff(board.bundle)))

# Downscale size + the map from source detector coordinates to the downscaled
# image's: pixel edges 0.5 and n + 0.5 map to themselves at both sizes, so
# u' = s·u + (1 − s)/2 per axis.
function _seg_resize(sz::NTuple{2, Int}, max_side::Integer)
    s = min(1.0, max_side / maximum(sz))
    out = s < 1 ? map(d -> max(1, round(Int, d * s)), sz) : sz
    sy, sx = out[1] / sz[1], out[2] / sz[2]
    S = @SMatrix [sx 0.0 (1 - sx) / 2; 0.0 sy (1 - sy) / 2; 0.0 0.0 1.0]
    return out, S
end

_to_uint8(img) = map(p -> round(UInt8, 255 * clamp(Float32(Gray(p)), 0.0f0, 1.0f0)), img)

"""
    _board_label!(labels, k, H_wi, rect) -> Int

Set `labels[i, j] = k` for every still-unlabelled pixel whose centre
back-projects into the world rectangle `rect` through `inv(H_wi)` (world → image,
detector coordinates, pixel `[i, j]` at `(x, y) = (j, i)`). Horizon-safe: the
test is `_in_board`'s, so pixels beyond the plane's horizon never wrap into the
board. Returns the number of pixels set.
"""
function _board_label!(labels::AbstractMatrix{UInt8}, k::UInt8, H_wi::AbstractMatrix, rect)
    nr, nc = size(labels)
    H = SMatrix{3, 3, Float64}(H_wi)
    H_iw = inv(H)
    w_ref = _horizon_ref(H, H_iw, rect)
    # Scan only the projected quad's bounding box when the whole rectangle is in
    # front of the camera (every corner's w agrees in sign with the centre's);
    # otherwise the quad is not the image of the rectangle and the full frame is
    # scanned.
    r1, r2, c1, c2 = 1, nr, 1, nc
    lo, hi = minimum(rect), maximum(rect)
    wc = (H * SVector((lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2, 1.0))[3]
    corners = ((lo[1], lo[2]), (hi[1], lo[2]), (hi[1], hi[2]), (lo[1], hi[2]))
    if all(((x, y),) -> (w = (H * SVector(x, y, 1.0))[3]; w != 0 && sign(w) == sign(wc)), corners)
        q = _project_quad(H, rect)
        xs = (q[1][1], q[2][1], q[3][1], q[4][1])
        ys = (q[1][2], q[2][2], q[3][2], q[4][2])
        all(isfinite, xs) && all(isfinite, ys) || return 0
        c1 = Int(clamp(floor(minimum(xs)), 1, nc + 1)); c2 = Int(clamp(ceil(maximum(xs)), 0, nc))
        r1 = Int(clamp(floor(minimum(ys)), 1, nr + 1)); r2 = Int(clamp(ceil(maximum(ys)), 0, nr))
    end
    n = 0
    @inbounds for j in c1:c2, i in r1:r2
        labels[i, j] == 0x00 || continue
        if _in_board(H_iw, w_ref, rect, j, i)
            labels[i, j] = k
            n += 1
        end
    end
    return n
end

# The sampling stride `_read_media_frames` used: sampled frame k is source frame
# 1 + (k − 1)·stride. A photo has one frame and stride 0.
function _media_stride(path; n_frames = nothing, stride = nothing)
    _is_image(path) && return 0
    isnothing(n_frames) || return _frame_stride(path, n_frames)
    return something(stride, 1)
end

"""
    _segmentation_media(frames, frame_dets, boards; media_path, stride, max_side,
                        min_inliers) -> NamedTuple

The sidecar record of one media item (see the layout at the top of this file).
`frames` are the sampled frames, `frame_dets` the quality-gated detections by
frame index (`frame_idx => [(uid, BoardDetection), …]`), `boards` every board
of the run (`uid => board`) — the label of board `uids[k]` is `k`, with `uids`
the sorted board ids, so a label means the same board in every frame. Frames
with no detection are kept: they are the negatives, and the review's first
candidates for a missed board.
"""
function _segmentation_media(
        frames::AbstractVector, frame_dets::AbstractDict, boards::AbstractDict;
        media_path::AbstractString, stride::Integer, max_side::Integer = 1024,
        min_inliers::Integer = 20,
    )
    uids = sort!(collect(String, keys(boards)))
    B, F = length(uids), length(frames)
    B < SEG_IGNORE_LABEL || throw(ArgumentError("at most $(Int(SEG_IGNORE_LABEL) - 1) boards fit a UInt8 label map; got $B"))
    slot = Dict(u => k for (k, u) in enumerate(uids))
    rects = Dict{String, Any}()
    src_size = size(first(frames))
    (nr, nc), S = _seg_resize(src_size, max_side)

    images = Array{UInt8, 3}(undef, nr, nc, F)
    labels = zeros(UInt8, nr, nc, F)
    homographies = fill(NaN, 3, 3, B, F)
    quads = fill(NaN32, 2, 4, B, F)
    n_inliers = zeros(Int32, B, F)
    quality = fill(NaN32, B, F)
    view_angles = fill(NaN32, B, F)
    areas = zeros(Int32, B, F)

    for f in 1:F
        frame = frames[f]
        size(frame) == src_size ||
            throw(DimensionMismatch("frame $f is $(size(frame)), frame 1 is $src_size"))
        small = (nr, nc) == src_size ? frame : imresize(frame, (nr, nc))
        images[:, :, f] .= _to_uint8(small)
        # Best detection first: where boards overlap, the stronger one keeps the pixel.
        dets = sort(get(frame_dets, f, Tuple{String, Any}[]); by = t -> -t[2].quality)
        for (uid, det) in dets
            haskey(slot, uid) || continue
            k = slot[uid]
            rect = get!(() -> _blob_rect(boards[uid]), rects, uid)
            H = S * SMatrix{3, 3, Float64}(to_homogeneous(det.model))
            homographies[:, :, k, f] .= H
            for (c, p) in enumerate(_project_quad(H, rect))
                quads[1, c, k, f] = p[1]; quads[2, c, k, f] = p[2]
            end
            n_inliers[k, f] = det.n_inliers
            quality[k, f] = det.quality
            lo, hi = minimum(rect), maximum(rect)
            view_angles[k, f] = _view_angle(H, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)
            areas[k, f] = _board_label!(view(labels, :, :, f), UInt8(k), H, rect)
        end
    end

    suspicion, flags = _seg_suspicion(labels, areas, n_inliers, view_angles; min_inliers)
    return (;
        name = first(splitext(basename(media_path))), source = String(media_path),
        stride = Int(stride), max_side = Int(max_side), source_size = collect(src_size),
        uids, images, labels,
        frame_idx = Int32.(1:F),
        video_frame = Int32[stride == 0 ? 1 : 1 + (f - 1) * stride for f in 1:F],
        homographies, quads, n_inliers, quality, view_angles, areas,
        suspicion, suspicion_flags = flags,
    )
end

# Review priority per frame: the weighted sum of the SEG_FLAG_* reasons that
# fire. A board counts as present in a frame when it has label pixels there.
function _seg_suspicion(labels, areas, n_inliers, view_angles; min_inliers::Integer)
    B, F = size(areas)
    npix = size(labels, 1) * size(labels, 2)
    present = areas .> 0
    flags = zeros(UInt8, F)
    for f in 1:F, k in 1:B
        prev = f > 1 && present[k, f - 1]
        next = f < F && present[k, f + 1]
        if !present[k, f]
            prev && next && (flags[f] |= SEG_FLAG_GAP)
            continue
        end
        1 < f < F && !prev && !next && (flags[f] |= SEG_FLAG_ISOLATED)
        n_inliers[k, f] < 2min_inliers && (flags[f] |= SEG_FLAG_LOW_INLIERS)
        areas[k, f] < 1.0e-3 * npix && (flags[f] |= SEG_FLAG_TINY)
        view_angles[k, f] > deg2rad(70) && (flags[f] |= SEG_FLAG_OBLIQUE)
        # Area, not mask IoU: at a sampling stride of tens of frames the camera
        # moves the board far enough that IoU fires on nearly every frame
        # (measured on the default artifacts, 2026-12-01).
        if prev
            a, b = minmax(areas[k, f], areas[k, f - 1])
            b > 2a && (flags[f] |= SEG_FLAG_AREA_JUMP)
        end
    end
    for f in 1:F
        any(view(present, :, f)) || (flags[f] |= SEG_FLAG_EMPTY)
    end
    suspicion = Float32[sum(w for (b, w, _) in _SEG_FLAG_WEIGHTS if fl & b != 0; init = 0.0f0) for fl in flags]
    return suspicion, flags
end

_seg_flag_names(fl::UInt8) = [name for (b, _, name) in _SEG_FLAG_WEIGHTS if fl & b != 0]

"""
    save_segmentation(path, seg) -> path

Write one media item's segmentation record (from the `.tracks` builder) into the
`.seg.h5` sidecar at `path` as the group `/media/<seg.name>`, replacing a group
of that name. See `examples/training/TRACKS_FORMAT.md` for the layout.
"""
function save_segmentation(path::AbstractString, seg)
    h5open(path, "cw") do fid
        a = HDF5.attributes(fid)
        haskey(a, "schema") || (a["schema"] = SEG_SCHEMA)
        haskey(a, "ignore_label") || (a["ignore_label"] = Int32(SEG_IGNORE_LABEL))
        gp = "media/$(seg.name)"
        haskey(fid, gp) && HDF5.delete_object(fid, gp)
        g = HDF5.create_group(fid, gp)
        nr, nc, _ = size(seg.images)
        g["images", chunk = (nr, nc, 1), compress = 4] = seg.images
        g["labels", chunk = (nr, nc, 1), compress = 4] = seg.labels
        g["frame_idx"] = seg.frame_idx
        g["video_frame"] = seg.video_frame
        g["homographies"] = seg.homographies
        g["quads"] = seg.quads
        g["n_inliers"] = seg.n_inliers
        g["quality"] = seg.quality
        g["view_angles"] = seg.view_angles
        g["areas"] = seg.areas
        g["suspicion"] = seg.suspicion
        g["suspicion_flags"] = seg.suspicion_flags
        ga = HDF5.attributes(g)
        ga["uids"] = seg.uids
        ga["source"] = seg.source
        ga["stride"] = Int64(seg.stride)
        ga["max_side"] = Int64(seg.max_side)
        ga["source_size"] = Int64.(seg.source_size)
        ga["foreground"] = SEG_FOREGROUND
    end
    return path
end

# Media groups already in a sidecar (resume).
function _seg_media_names(path)
    isfile(path) || return Set{String}()
    return h5open(path, "r") do fid
        haskey(fid, "media") ? Set{String}(keys(fid["media"]::HDF5.Group)) : Set{String}()
    end
end

# =============================================================================
# Review page
# =============================================================================

"""
    write_seg_review(review_dir, seg_paths...; thumb_max_side = 640, full_images = true) -> html_path

Write a static review page for `.seg.h5` sidecars: `review_dir/review.html` plus
a thumbnail and a label-overlay PNG per frame under `review_dir/thumbs/`, and
(`full_images`) the stored frame at full sidecar resolution, which the zoomable
single view shows (mouse wheel zooms, right/middle-drag pans, `0` resets).

The page is one self-contained file (no server; copy the folder off a headless
machine and open it in a browser). Frames are listed by suspicion, highest
first, with the reasons shown; the projected blob boxes and the label map are
drawn over each frame. Keys: `a` accept, `r` reject (wrong label), `m` a board
was missed, `u` clear, `space` overlay on/off, `j`/`k` (or arrows) next/previous,
`g` grid/single view.

Missed boards are annotated on the page: `e` enters edit mode (single view);
four clicks on a board's corners add a "board" polygon (shift-click for a free
polygon, Enter closes it), `t` switches to "ignore" polygons for regions that
should not be learned, corners can be dragged, `c` copies the previous frame's
polygons (for video), `x` deletes one. A frame with a board polygon is marked
"fixed".

Decisions autosave in the browser and are exported as `review.json`:
`{"version": 2, "verdicts": {"<media>/<frame_idx>": "accept" | "reject" |
"missed" | "fixed"}, "polygons": {"<media>/<frame_idx>": [{"cls": "board" |
"ignore", "pts": [[fx, fy], …]}]}}`, points as image fractions. The Python
predetector dataset (`python/blobboards_seg`) reads it.
"""
function write_seg_review(review_dir::AbstractString, seg_paths::AbstractString...; thumb_max_side::Integer = 640, full_images::Bool = true)
    isempty(seg_paths) && throw(ArgumentError("write_seg_review(review_dir, seg_paths...): no sidecar given"))
    for p in seg_paths
        isfile(p) || throw(ArgumentError("write_seg_review(review_dir, seg_paths...): $p is not a file"))
    end
    mkpath(review_dir)
    entries = Dict{String, Any}[]
    media_index = Dict{String, Any}[]
    for path in seg_paths
        h5open(path, "r") do fid
            haskey(fid, "media") || return
            for name in sort!(collect(keys(fid["media"]::HDF5.Group)))
                g = fid["media/$name"]
                uids = read(HDF5.attributes(g)["uids"])
                palette = board_palette(uids)
                colors = [let c = palette[u]
                    "#" * join(string(round(Int, 255 * clamp(Float64(x), 0, 1)); base = 16, pad = 2) for x in (c.r, c.g, c.b))
                end for u in uids]
                push!(media_index, Dict{String, Any}(
                    "name" => name, "file" => basename(path), "uids" => uids, "colors" => colors,
                    "source" => read(HDF5.attributes(g)["source"]),
                ))
                images = g["images"]; labels = g["labels"]
                nr, nc, F = size(images)
                (tr, tc), _ = _seg_resize((nr, nc), thumb_max_side)
                frame_idx = read(g["frame_idx"]); video_frame = read(g["video_frame"])
                quads = read(g["quads"]); n_inliers = read(g["n_inliers"])
                areas = read(g["areas"])
                suspicion = read(g["suspicion"]); flags = read(g["suspicion_flags"])
                tdir = joinpath(review_dir, "thumbs", name)
                mkpath(tdir)
                rgb = [RGBA{N0f8}(palette[u].r, palette[u].g, palette[u].b, 0.45) for u in uids]
                for f in 1:F
                    img = images[:, :, f]
                    lab = labels[:, :, f]
                    thumb = (tr, tc) == (nr, nc) ? img : round.(UInt8, clamp.(imresize(Float32.(img), (tr, tc)), 0, 255))
                    # Nearest-neighbour label thumbnail: a label is a class, never averaged.
                    ii = [clamp(round(Int, (i - 0.5) * nr / tr + 0.5), 1, nr) for i in 1:tr]
                    jj = [clamp(round(Int, (j - 0.5) * nc / tc + 0.5), 1, nc) for j in 1:tc]
                    ov = [let l = lab[ii[i], jj[j]]
                        l == 0x00 ? RGBA{N0f8}(0, 0, 0, 0) :
                            l == SEG_IGNORE_LABEL ? RGBA{N0f8}(1, 0, 0, 0.45) : rgb[l]
                    end for i in 1:tr, j in 1:tc]
                    stem = lpad(frame_idx[f], 6, '0')
                    PNGFiles.save(joinpath(tdir, "$stem.png"), reinterpret(Gray{N0f8}, thumb))
                    # The stored frame itself, for the zoomed single view: the
                    # resolution the labels (and training) live at.
                    full_images && (tr, tc) != (nr, nc) &&
                        PNGFiles.save(joinpath(tdir, "$(stem)_f.png"), reinterpret(Gray{N0f8}, img))
                    PNGFiles.save(joinpath(tdir, "$(stem)_m.png"), ov)
                    boards = Dict{String, Any}[]
                    for k in axes(quads, 3)
                        areas[k, f] > 0 || continue
                        # Quad corners in [0, 1] image fractions (pixel edges at 0.5, n + 0.5).
                        q = [[(quads[1, c, k, f] - 0.5) / nc, (quads[2, c, k, f] - 0.5) / nr] for c in 1:4]
                        # A corner on (or behind) the horizon has no finite image: draw the mask only.
                        all(c -> all(isfinite, c), q) || (q = Vector{Float64}[])
                        push!(boards, Dict{String, Any}(
                            "k" => k, "quad" => q, "n_inliers" => Int(n_inliers[k, f]),
                            "area" => areas[k, f] / (nr * nc),
                        ))
                    end
                    push!(entries, Dict{String, Any}(
                        "key" => "$name/$(frame_idx[f])", "media" => name,
                        "frame_idx" => Int(frame_idx[f]), "video_frame" => Int(video_frame[f]),
                        "thumb" => "thumbs/$name/$stem.png", "mask" => "thumbs/$name/$(stem)_m.png",
                        "full" => full_images && (tr, tc) != (nr, nc) ? "thumbs/$name/$(stem)_f.png" : "thumbs/$name/$stem.png",
                        "suspicion" => suspicion[f], "flags" => _seg_flag_names(flags[f]),
                        "boards" => boards, "aspect" => tc / tr,
                    ))
                end
            end
        end
    end
    sort!(entries; by = e -> (-e["suspicion"], e["media"], e["frame_idx"]))
    index = Dict{String, Any}("media" => media_index, "frames" => entries)
    # Embedded in a <script> element: `</` would end it early.
    index_js = replace(JSON.json(index), "</" => "<\\/")
    template = read(pkgdir(@__MODULE__, "assets", "seg_review.html"), String)
    html_path = joinpath(review_dir, "review.html")
    write(html_path, replace(template, "__SEG_REVIEW_INDEX__" => index_js))
    return html_path
end
