# The predetector's segmentation sidecar (`.seg.h5`, src/segmentation.jl): the
# label map is exactly the projected blob box, horizon-safe; frames without a
# detection are kept and flagged; the record round-trips through HDF5; the
# review page is written. And the `.tracks` `coords` normalization (x by the
# width, y by the height — 51303e5 had them swapped).

using BlobBoards: GeometryBasics, HDF5, SMatrix, SVector, Gray
using VisualGeometryToolkitCore: HomographyMat, dpi
const BB = BlobBoards

@testset "coords normalize x by the width, y by the height" begin
    @test BB._normalized_coords((10.0, 20.0), (100, 50)) ≈ [0.2, 0.2]
    @test BB._normalized_coords((50.0, 100.0), (100, 50)) ≈ [1.0, 1.0]
end

@testset "segmentation sidecar" begin
    dir = mktempdir()
    blob_board("A5"; blob_sizes = suggest_blob_sizes(600dpi, "A5"), dir)
    board = load_board(only(filter(endswith(".json"), readdir(dir; join = true))))
    rect = BB._blob_rect(board)
    # The blob box sits inside the sheet.
    sheet = BB.Rect(board.bundle, :world)
    @test all(minimum(rect) .>= minimum(sheet)) && all(maximum(rect) .<= maximum(sheet))

    # World mm (y-up, centred) → a 900×1400 frame, mild perspective.
    H = SMatrix{3, 3, Float64}(2.0, 0.0, 0.0005, 0.0, -2.0, 0.0002, 700.0, 450.0, 1.0)
    det(q) = (; model = HomographyMat(H), quality = q, n_inliers = 80)
    frames = [fill(Gray{Float32}(0.5), 900, 1400) for _ in 1:4]
    fd = Dict(1 => [(board.uid, det(0.9))], 2 => [(board.uid, det(0.8))], 4 => [(board.uid, det(0.8))])
    seg = BB._segmentation_media(
        frames, fd, Dict(board.uid => board);
        media_path = "/media/clip.mp4", stride = 3, max_side = 700, min_inliers = 20,
    )
    @test size(seg.images) == (450, 700, 4)
    @test seg.video_frame == [1, 4, 7, 10]
    @test seg.uids == [board.uid]

    # Label ≡ point-in-polygon of the projected blob box (the whole box is in
    # front of the camera here, so its quad IS its image).
    Hs = SMatrix{3, 3}(seg.homographies[:, :, 1, 1])
    poly = GeometryBasics.Polygon([GeometryBasics.Point2(p...) for p in BB._project_quad(Hs, rect)])
    ref = [GeometryBasics.Point2(Float64(j), Float64(i)) ∈ poly for i in 1:450, j in 1:700]
    lab = seg.labels[:, :, 1] .== 0x01
    @test count(ref .& lab) / count(ref .| lab) > 0.99
    @test seg.areas[1, 1] == count(lab) > 0

    # Frame 3 has no detection: kept, empty, flagged as a gap (tracked before and after).
    @test all(iszero, seg.labels[:, :, 3])
    @test all(isnan, seg.homographies[:, :, 1, 3])
    @test "gap" in BB._seg_flag_names(seg.suspicion_flags[3])
    @test "empty" in BB._seg_flag_names(seg.suspicion_flags[3])
    @test seg.suspicion[3] == maximum(seg.suspicion)

    # Horizon: a strongly tilted plane whose horizon crosses the image. No
    # labelled pixel may lie beyond it (where back-projection wraps).
    Ht = SMatrix{3, 3, Float64}(2.0, 0.0, 0.0, 0.0, -2.0, 0.02, 350.0, 225.0, 1.0)
    labels = zeros(UInt8, 450, 700)
    n = BB._board_label!(labels, 0x01, Ht, rect)
    @test n > 0
    l = inv(Ht)' * SVector(0.0, 0.0, 1.0)          # vanishing line of the plane in the image
    wc = (Ht * SVector(0.0, 0.0, 1.0))[3]
    side(i, j) = sign(l[1] * j + l[2] * i + l[3])
    s_board = side(round(Int, 225.0 / wc), round(Int, 350.0 / wc))
    @test all(side(I[1], I[2]) == s_board for I in findall(==(0x01), labels))

    # Round trip + resume key + review page.
    path = joinpath(dir, "t.seg.h5")
    BB.save_segmentation(path, seg)
    @test BB._seg_media_names(path) == Set(["clip"])
    HDF5.h5open(path) do f
        @test read(HDF5.attributes(f)["schema"]) == BB.SEG_SCHEMA
        g = f["media/clip"]
        @test read(g["labels"]) == seg.labels
        @test read(g["images"]) == seg.images
        @test read(HDF5.attributes(g)["uids"]) == [board.uid]
        @test read(HDF5.attributes(g)["stride"]) == 3
    end
    html = BB.write_seg_review(joinpath(dir, "review"), path)
    page = read(html, String)
    @test !occursin("__SEG_REVIEW_INDEX__", page)
    @test occursin("\"clip/3\"", page)
    @test isfile(joinpath(dir, "review", "thumbs", "clip", "000001.png"))
    @test isfile(joinpath(dir, "review", "thumbs", "clip", "000001_m.png"))
    @test_throws ArgumentError BB.write_seg_review(joinpath(dir, "r2"), joinpath(dir, "missing.seg.h5"))
end
