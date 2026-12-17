using CrowdPhot, TOML
using CrowdPhot.Joint: TanGrid, JointImage, JointLoopOptions, fit_joint_multipass, world_to_grid
using CrowdPhot.PSF: ImagePSF

const root = only(ARGS)
const cfg = TOML.parsefile(joinpath(root, "input.toml"))

function array(name)
    shape = Int.(cfg["shapes"][name])
    data = Array{Float64}(undef, reverse(shape)...)
    open(io -> read!(io, data), joinpath(root, name * ".bin"))
    if Base.ENDIAN_BOM != 0x04030201
        data .= reinterpret(Float64, ltoh.(reinterpret(UInt64, data)))
    end
    return permutedims(data, reverse(1:length(shape)))
end

# Invert the FITS TAN projection using the fitted alignment, in double precision.
function pixel_to_sky(geom, ra, dec)
    cx, cy, cd11, cd12, cd21, cd22 = geom
    ra0, dec0 = deg2rad(ra), deg2rad(dec)
    s, c = sincos(dec0)
    return (y, x) -> begin
        dx, dy = x - cx, y - cy
        xi = deg2rad(cd11 * dx + cd12 * dy)
        eta = deg2rad(cd21 * dx + cd22 * dy)
        d = c - eta * s
        mod(rad2deg(ra0 + atan(xi, d)), 360.0), rad2deg(atan(s + eta * c, hypot(d, xi)))
    end
end

function write_csv(name, names, rows)
    open(joinpath(root, name * ".csv"), "w") do io
        println(io, join(names, ','))
        for row in rows
            println(io, join(row, ','))
        end
    end
end

function main()
    sci, weight, geometry = array("sci"), array("weight"), array("geometry")
    n, ny, nx = size(sci)
    ra, dec = cfg["sky_origin"]
    frame = TanGrid(ra, dec, 0.11, ceil(Int, 1.6ny), ceil(Int, 1.6nx))
    psf = ImagePSF(array("psf"); oversampling=cfg["oversampling"], normalize=false)
    detect = cfg["mode"] == "detect"
    wings = detect ? ImagePSF(array("wings"); oversampling=cfg["oversampling"], normalize=false) : nothing
    images = [JointImage(
        @view(sci[i, :, :]), @view(weight[i, :, :]), psf,
        pixel_to_sky(@view(geometry[i, :]), ra, dec); band=:f146, wings,
    ) for i in 1:n]
    if haskey(cfg["shapes"], "probe")
        open(io -> foreach(row -> println(io, join(row, ',')), eachrow(array("probe"))),
             joinpath(root, "probe.csv"), "w")
    end
    if detect
        run = fit_joint_multipass(images, frame; columns=(:spike_ratio,), show_trace=true)
        cat = run.catalog
        write_csv("catalog", (:ra, :dec, :flux, :spike_ratio),
                  zip(cat.ra, cat.dec, cat.flux_f146, cat.spike_ratio))
    else
        stars = array("stars")
        uv = [world_to_grid(frame, a, d) for (a, d) in eachrow(stars[:, 1:2])]
        initial = (; u=first.(uv), v=last.(uv), flux_f146=stars[:, 3])
        options = JointLoopOptions(detect=false, initial_prune=false, initial_fixed_positions=true)
        run = fit_joint_multipass(
            images, frame; columns=(:flux_forced,), initial_catalog=initial, options, show_trace=true,
        )
        cat, forced = run.catalog, run.forced
        write_csv("catalog", (:initial_row, :ra, :dec, :flux),
                  zip(cat.initial_row, cat.ra, cat.dec, cat.flux_f146))
        keep = Set(Int.(array("keep")) .+ 1)
        by_id = Dict(zip(cat.source_id, cat.initial_row))
        write_csv("forced", (:initial_row, :image, :flux, :flux_err, :x, :y),
                  ((by_id[r.source_id], r.image, r.flux, r.flux_err, r.x - 1, r.y - 1)
                   for r in forced if by_id[r.source_id] in keep))
        write_csv("dropped", (:initial_row, :pass, :reason),
                  zip(run.initial_dropped.initial_row, run.initial_dropped.pass, run.initial_dropped.reason))
    end
end

main()
