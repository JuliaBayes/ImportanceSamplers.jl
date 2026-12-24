module Figures

using CairoMakie, ImportanceSamplers, Statistics, LinearAlgebra
using DensityInterface: logdensityof

const blue = "#4063d8"
const purple = "#9558b2"
const red = "#cb3c33"
const green = "#389826"

canvas() = Figure(size=(720, 320), fontsize=17, figure_padding=16)

function panel(position; options...)
    return Axis(position; topspinevisible=false, rightspinevisible=false,
                xgridvisible=false, ygridcolor=(:black, 0.08), options...)
end

function finish(fig, filename)
    save(filename, fig; pt_per_unit=1)
    return nothing
end

function overview(samples, proposal)
    fig = canvas()
    ax = panel(fig[1, 1]; xlabel="Distance from the origin", ylabel="Density")
    radial(r, s) = sqrt(2 / π) * r^2 * exp(-0.5 * (r/s)^2) / s^3
    r = 0:0.025:6
    σ = first(std(proposal))
    lines!(ax, r, radial.(r, 1); color=blue, linewidth=3, label="Target")
    lines!(ax, r, radial.(r, σ); color=purple, linewidth=3, linestyle=:dash, label="Proposal")
    radii = norm.(eachcol(samples.samples[:, 1:32]))
    w = normalized_weights(samples)[1:32]
    scatter!(ax, radii, radial.(radii, σ); color=(red, 0.7), markersize=18sqrt.(w ./ maximum(w)))
    axislegend(ax; framevisible=false)
    finish(fig, "weights.svg")
end

function histograms(samples)
    fig = canvas()
    x = samples.samples[1, :]
    width = ceil(maximum(abs, x))
    grid = -4:0.025:4
    for (i, title) in enumerate(("Unweighted draws", "Weighted draws"))
        ax = panel(fig[1, i]; title, xlabel="First coordinate", ylabel=i == 1 ? "Density" : "")
        hist!(ax, x; bins=-width:0.2:width, normalization=:pdf, color=(purple, 0.55),
              weights=i == 1 ? ones(length(x)) : normalized_weights(samples))
        lines!(ax, grid, exp.(-grid.^2 ./ 2) ./ sqrt(2π); color=blue, linewidth=3)
        limits!(ax, -4, 4, 0, 0.46)
    end
    finish(fig, "histograms.svg")
end

function integration(contributions)
    fig = canvas()
    ax = panel(fig[1, 1]; xlabel="Draws", ylabel="Integral estimate", xscale=log10,
               xticks=([100, 500, 2000, 10000, 20000], ["100", "500", "2,000", "10,000", "20,000"]))
    n = round.(Int, exp10.(range(2, log10(length(contributions)); length=120)))
    batches = [view(contributions, 1:i) for i in n]
    estimate = mean.(batches)
    se = std.(batches) ./ sqrt.(n)
    band!(ax, n, estimate .- 2se, estimate .+ 2se; color=(blue, 0.16))
    lines!(ax, n, estimate; color=blue, linewidth=2)
    hlines!(ax, [π^(3/2)]; color=red, linewidth=2, linestyle=:dash)
    finish(fig, "integral.svg")
end

function prediction(samples, predictors, probability)
    fig = canvas()
    ax = panel(fig[1, 1]; xlabel="First predictor", ylabel="Success probability")
    grid = -3:0.05:3
    summaries = map(grid) do x
        row = [1.0, x, predictors[3]]
        probabilities = [inv(1 + exp(-dot(row, β))) for β in eachcol(samples.samples)]
        posterior = WeightedSamples(probabilities, samples.logweights)
        lo, hi = quantile(posterior, [0.025, 0.975])
        (mean(posterior), lo, hi)
    end
    band!(ax, grid, getindex.(summaries, 2), last.(summaries); color=(blue, 0.18))
    lines!(ax, grid, first.(summaries); color=blue, linewidth=3)
    scatter!(ax, predictors[2], probability; color=red, markersize=13)
    ylims!(ax, 0, 1)
    finish(fig, "prediction.svg")
end

function proposals()
    fig = canvas()
    grid = -3.5:0.025:3.5
    target = SphericalGaussian(0.0, 1.0)
    density = panel(fig[1, 1]; xlabel="x", ylabel="Density")
    ratio = panel(fig[1, 2]; xlabel="x", ylabel="Log weight")
    for (σ, color, style) in ((0.6, red, :dot), (1.0, blue, :solid), (1.8, purple, :dash))
        q = SphericalGaussian(0.0, σ)
        logq = logdensityof.(Ref(q), grid)
        lines!(density, grid, exp.(logq); color, linestyle=style, linewidth=3, label="σ = $σ")
        lines!(ratio, grid, logdensityof.(Ref(target), grid) .- logq;
               color, linestyle=style, linewidth=3)
    end
    Legend(fig[0, :], density; orientation=:horizontal, framevisible=false)
    finish(fig, "widths.svg")
end

function plain(samples)
    fig = canvas()
    r = norm.(eachcol(samples.samples))
    keep = 1:500
    ax = panel(fig[1, 1]; xlabel="Distance from the origin", ylabel="Normalized weight × draw count")
    hlines!(ax, [1]; color=:gray, linestyle=:dash)
    scatter!(ax, r[keep], (length(samples) .* normalized_weights(samples))[keep];
             markersize=6, color=(blue, 0.6))
    finish(fig, "student.svg")
end

function mixture(bank, logtarget)
    fig = canvas()
    ax = panel(fig[1, 1]; xlabel="x", ylabel="Density")
    x = -6:0.025:6
    terms = [a .* exp.(logdensityof.(Ref(q), x)) for (a, q) in zip(bank.masses, bank.proposals)]
    for (term, color) in zip(terms, (green, purple))
        band!(ax, x, zero(x), term; color=(color, 0.22))
        lines!(ax, x, term; color, linewidth=1.5)
    end
    lines!(ax, x, sum(terms); color=purple, linestyle=:dash, linewidth=3, label="Mixture")
    lines!(ax, x, exp.(logtarget.(x)); color=blue, linewidth=3, label="Target")
    axislegend(ax; position=:lt, framevisible=false)
    finish(fig, "mixture.svg")
end

function amis(proposals)
    fig = Figure(size=(720, 245), fontsize=17)
    θ = range(0, 2π; length=256)
    circle = [cos.(θ)'; sin.(θ)']
    target = [1, -1] .+ [1.0 0; 0.8 0.6] * circle
    for (i, q) in enumerate(proposals)
        ax = panel(fig[1, i]; title="Round $i", xlabel="x₁", ylabel=i == 1 ? "x₂" : "",
                   aspect=DataAspect(), xticks=-3:3:3, yticks=-3:3:3)
        ellipse = mean(q) .+ cholesky(cov(q)).L * circle
        lines!(ax, ellipse[1, :], ellipse[2, :]; color=purple, linewidth=3)
        lines!(ax, target[1, :], target[2, :]; color=blue, linewidth=2, linestyle=:dash)
        limits!(ax, -3, 3, -3, 3)
    end
    finish(fig, "rounds.svg")
end

function clipping(samples)
    fig = canvas()
    ax = panel(fig[1, 1]; xlabel="Rank within the first round", ylabel="Ratio relative to maximum")
    logw = sort(samples.logweights[samples.provenance.round .== 1]; rev=true)
    cutoff = isqrt(length(logw))
    w = exp.(logw[1:3cutoff] .- logw[1])
    lines!(ax, w; color=blue, linewidth=3, label="Estimation")
    lines!(ax, min.(w, w[cutoff]); color=purple, linewidth=3, linestyle=:dash, label="Fitting")
    scatter!(ax, cutoff, w[cutoff]; color=red, markersize=11)
    axislegend(ax; framevisible=false)
    finish(fig, "clipping.svg")
end

function population(local_samples, global_samples)
    fig = canvas()
    axes = map(enumerate((local_samples, global_samples))) do (i, samples)
        name = i == 1 ? "Local" : "Global"
        ax = panel(fig[1, i]; title=name, xlabel="First coordinate",
                   ylabel=i == 1 ? "Round" : "", yticks=1:4, yreversed=true)
        (; round, proposal_id) = samples.provenance
        for t in 1:4, j in 1:2
            idx = findall((round .== t) .& (proposal_id .== j))[1:48]
            scatter!(ax, samples.samples[1, idx], fill(t + (j-1.5)*0.25, length(idx));
                     color=j == 1 ? (purple, 0.45) : (green, 0.45), markersize=6)
        end
        vlines!(ax, [-3, 3]; color=blue, linestyle=:dash)
        ax
    end
    linkxaxes!(axes...)
    finish(fig, "resampling.svg")
end

function apis(samples, bank, logtarget)
    fig = canvas()
    ax = panel(fig[1, 1]; xlabel="First coordinate", ylabel="Log ratio")
    idx = findall((samples.provenance.round .== 1) .& (samples.provenance.proposal_id .== 1))[1:250]
    draws = samples.samples[:, idx]
    q = first(bank.proposals)
    fitting = [logtarget(x) - logdensityof(q, x) for x in eachcol(draws)]
    scatter!(ax, draws[1, :], fitting; marker=:utriangle, markersize=7, color=(purple, 0.7),
             label="Local fit" => (; markersize=16))
    scatter!(ax, draws[1, :], samples.logweights[idx]; markersize=5, color=(blue, 0.7),
             label="Estimation" => (; markersize=12))
    axislegend(ax; position=:lt, framevisible=false)
    finish(fig, "local.svg")
end

function cais(samples)
    fig = canvas()
    (; round, proposal_id) = samples.provenance
    fitted = samples.diagnostics.local_ess
    for j in 1:2
        ax = panel(fig[1, j]; title="Proposal $j", xlabel="Round", xticks=1:4,
                   ylabel=j == 1 ? "Local weight ESS" : "")
        raw = map(1:4) do t
            group = samples[(round .== t) .& (proposal_id .== j)]
            inv(sum(abs2, normalized_weights(group)))
        end
        hlines!(ax, [300]; color=red, linestyle=:dot, linewidth=2)
        scatterlines!(ax, raw; color=blue, markersize=12)
        scatterlines!(ax, fitted[j, :]; color=purple, linestyle=:dash, markersize=7)
        ylims!(ax, 0, 1050)
    end
    finish(fig, "tempering.svg")
end

function lais(walk, tuned, interacting)
    fig = canvas()
    axes = map(enumerate((walk, tuned, interacting))) do (i, samples)
        ax = panel(fig[1, i]; title=("RWM", "RAM", "SMH")[i], xlabel="Round",
                   xticks=[1, 4, 7, 10], ylabel=i == 1 ? "Mean first coordinate" : "")
        (; round, proposal_id) = samples.provenance
        hlines!(ax, [0]; color=:gray, linestyle=:dot)
        for j in 1:2
            centres = [mean(samples.samples[1, (round .== t) .& (proposal_id .== j)]) for t in 1:10]
            scatterlines!(ax, centres; color=j == 1 ? purple : green,
                          marker=j == 1 ? :circle : :diamond, markersize=8)
        end
        ax
    end
    linkyaxes!(axes...)
    finish(fig, "lower.svg")
end

function hamiltonian(independent, fixed, fitted)
    fig = canvas()
    ax = panel(fig[1, 1]; xlabel="Fraction of draws, largest weight first",
               ylabel="Cumulative weight")
    lines!(ax, [0, 1], [0, 1]; color=:gray, linestyle=:dot, label="Equal weights")
    for (s, name, color, style) in ((independent, "HMC-LAIS", purple, :dash),
                                    (fixed, "HAIS", blue, :solid),
                                    (fitted, "HAIS with width fitting", green, :dashdot))
        mass = cumsum(sort(normalized_weights(s); rev=true))
        k = unique(round.(Int, exp10.(range(0, log10(length(s)); length=400))))
        lines!(ax, [0; k ./ length(s)], [0; mass[k]]; color, linestyle=style, label=name, linewidth=3)
    end
    axislegend(ax; position=:rb, framevisible=false)
    finish(fig, "concentration.svg")
end

function backtracking(bank, logtarget, gradient!, samples)
    fig = canvas()
    ax = panel(fig[1, 1]; xlabel="Step fraction", ylabel="Log target", xticks=0:0.25:1)
    q = first(bank.proposals)
    m = mean(q)
    g = similar(m)
    gradient!(g, m)
    direction = cov(q) * g
    score(t) = logtarget(m .+ t .* direction)
    steps = 0:0.01:1
    lines!(ax, steps, score.(steps); color=blue, linewidth=3)
    hlines!(ax, [score(0)]; color=:gray, linestyle=:dash)
    accepted = samples.diagnostics.accepted_steps[1, 1]
    scatter!(ax, 1, score(1); color=red, marker=:xcross, markersize=18)
    scatter!(ax, accepted, score(accepted); color=green, markersize=14)
    finish(fig, "backtracking.svg")
end

function tail(samples, smoothed)
    fig = canvas()
    ax = panel(fig[1, 1]; xlabel="Rank, largest first", ylabel="Normalized weight",
               xscale=log10, yscale=log10)
    for (s, name, color, style) in ((samples, "Raw", blue, :solid),
                                    (smoothed, "Smoothed", purple, :dash))
        w = sort(normalized_weights(s); rev=true)
        lines!(ax, 1:150, w[1:150]; label=name, color, linestyle=style, linewidth=3)
    end
    axislegend(ax; framevisible=false)
    finish(fig, "tail.svg")
end

function errors(raw, adjusted, label, file)
    fig = canvas()
    ax = panel(fig[1, 1]; xlabel="Absolute error before correction", ylabel=label,
               xscale=log10, yscale=log10, aspect=1.6)
    lo, hi = extrema(abs, [raw; adjusted])
    lines!(ax, [lo, hi], [lo, hi]; color=:gray, linestyle=:dash, linewidth=2)
    scatter!(ax, abs.(raw), abs.(adjusted); color=(blue, 0.62), markersize=7)
    finish(fig, file)
end

function transport(samples, fit)
    fig = canvas()
    x, y = eachrow(samples.samples[:, 1:600])
    z = y .- only(fit.transform.coefficients) .* (x.^2 .- 1)
    for (i, title) in enumerate(("Latent proposal", "Mapped proposal"))
        ax = panel(fig[1, i]; title, xlabel=i == 1 ? "z₁" : "x₁", ylabel=i == 1 ? "z₂" : "x₂")
        scatter!(ax, x, i == 1 ? z : y; markersize=5, color=(purple, 0.52))
        if i == 2
            grid = -3:0.02:3
            lines!(ax, grid, 1.25 .* (grid.^2 .- 1); color=blue, linewidth=2.5)
        end
        limits!(ax, -3, 3, -5, 9)
    end
    finish(fig, "transport.svg")
end

end
